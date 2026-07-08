# (C) Copyright 2025 WeatherGenerator contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import torch
from astropy_healpix import healpy
from torch.utils.checkpoint import checkpoint

from weathergen.common.config import Config
from weathergen.datasets.batch import ModelBatch
from weathergen.model.engines import (
    EmbeddingEngine,
    GlobalAssimilationEngine,
    Local2GlobalAssimilationEngine,
    Local2GlobalSumEngine,
    LocalAssimilationEngine,
    QueryAggregationEngine,
)

# from weathergen.model.model import ModelParams
from weathergen.model.parametrised_prob_dist import LatentInterpolator
from weathergen.model.positional_encoding import positional_encoding_harmonic


def interleave_extra_tokens(tokens_extra, tokens_cells, batch_lens):
    """
    Prepend each sample's extra (class/register) tokens to its packed cell tokens.

    Equivalent to splitting tokens_cells by batch_lens and concatenating
    [extra_0, cells_0, extra_1, cells_1, ...], but built via index assignment with
    host-known sizes so no host-device sync is required (torch.split with a lens
    tensor syncs once per element).

    tokens_extra: (num_samples, num_extra, dim)
    tokens_cells: (total_cell_tokens, dim), packed sample-major
    batch_lens:   (num_samples,) cell-token count per sample, on device
    """
    dev = tokens_cells.device
    num_samples, num_extra = tokens_extra.shape[0], tokens_extra.shape[1]
    total = tokens_cells.shape[0]
    out_len = total + num_samples * num_extra

    # target position of each cell token: shifted right by the extra tokens of all
    # samples up to and including its own
    sample_idx = torch.repeat_interleave(
        torch.arange(num_samples, device=dev),
        batch_lens.to(torch.int64),
        output_size=total,
    )
    cell_pos = torch.arange(total, device=dev) + (sample_idx + 1) * num_extra

    # target positions of the extra tokens: a block of num_extra before each sample's
    # cell tokens
    zero = torch.zeros(1, dtype=torch.int64, device=dev)
    sample_starts = torch.cat([zero, batch_lens.to(torch.int64).cumsum(0)[:-1]])
    extra_starts = sample_starts + torch.arange(num_samples, device=dev) * num_extra
    extra_pos = (extra_starts.unsqueeze(1) + torch.arange(num_extra, device=dev)).flatten()

    dtype = torch.result_type(tokens_cells, tokens_extra)
    out = torch.empty(out_len, tokens_cells.shape[-1], device=dev, dtype=dtype)
    out[extra_pos] = tokens_extra.reshape(-1, tokens_extra.shape[-1]).to(dtype)
    out[cell_pos] = tokens_cells.to(dtype)
    return out


def pack_cell_coords(rope_cell_coords, cell_mask_flat, num_extra, out_len):
    """
    Build per-token coords matching the interleaved token order produced by
    interleave_extra_tokens: zeros for extra tokens, per-cell coords for cell tokens.

    Equivalent to a per-sample loop with boolean-mask reads (each of which syncs to
    size its result), but done via a scatter with a dummy slot for masked cells.

    rope_cell_coords: (num_cells, 2)
    cell_mask_flat:   (num_samples * num_cells,) bool, sample-major
    num_extra:        number of extra (class/register) tokens per sample
    out_len:          total number of interleaved tokens
    """
    dev = rope_cell_coords.device
    num_cells = rope_cell_coords.shape[0]
    num_samples = cell_mask_flat.shape[0] // num_cells

    # target position per (sample, cell): rank among all unmasked cells (their packed
    # order) shifted by the extra-token blocks of all samples up to and including its
    # own; masked cells are routed to a dummy slot past the end
    rank = cell_mask_flat.to(torch.int64).cumsum(0) - 1
    sample_of_cell = torch.arange(num_samples, device=dev).repeat_interleave(num_cells)
    pos_full = rank + (sample_of_cell + 1) * num_extra
    pos_full = torch.where(
        cell_mask_flat, pos_full, torch.full_like(pos_full, out_len)
    )

    coords_buf = torch.zeros(out_len + 1, 2, device=dev, dtype=rope_cell_coords.dtype)
    coords_buf[pos_full] = rope_cell_coords.repeat(num_samples, 1)
    return coords_buf[:out_len]


class EncoderModule(torch.nn.Module):
    name: "EncoderModule"

    def __init__(self, cf: Config, sources_size, targets_num_channels, targets_coords_size) -> None:
        """
        Initialize the EmbeddingEngine with the configuration.

        :param cf: Configuration object containing parameters for the engine.
        :param sources_size: List of source sizes for each stream.
        :param stream_names: Ordered list of stream identifiers aligned with cf.streams.
        """
        super(EncoderModule, self).__init__()
        self.cf = cf

        self.healpix_level = cf.healpix_level
        self.num_healpix_cells = 12 * 4**self.healpix_level

        self.cf = cf
        self.sources_size = sources_size
        self.targets_num_channels = targets_num_channels
        self.targets_coords_size = targets_coords_size

        self.ae_aggregation_engine: QueryAggregationEngine | None = None
        self.ae_global_engine: GlobalAssimilationEngine | None = None
        self.ae_local_engine: LocalAssimilationEngine | None = None
        self.ae_local_global_engine: Local2GlobalAssimilationEngine | None = None
        self.embed_engine: EmbeddingEngine | None = None
        self.interpolator_latents: LatentInterpolator | None = None

        # embedding engine
        # determine stream names once so downstream components use consistent keys
        self.stream_names = list(cf.streams.keys())
        # separate embedding networks for differnt observation types
        self.embed_engine = EmbeddingEngine(cf, self.sources_size)

        assert cf.ae_global_att_dense_rate == 1.0, "Local attention not adapted for register tokens"
        self.num_register_tokens = cf.num_register_tokens
        self.num_class_tokens = cf.num_class_tokens

        # local assimilation engine
        self.ae_local_engine = LocalAssimilationEngine(cf)

        if cf.latent_noise_kl_weight > 0.0:
            self.interpolator_latents = LatentInterpolator(
                gamma=cf.latent_noise_gamma,
                dim=cf.ae_local_dim_embed,
                use_additive_noise=cf.latent_noise_use_additive_noise,
                deterministic=cf.latent_noise_deterministic_latents,
            )

        # local -> global assimilation engine adapter
        ae_adapter_type = cf.get("ae_adapter_type", "cross_attention")
        if ae_adapter_type == "sum":
            self.ae_local_global_engine = Local2GlobalSumEngine(cf)
        else:
            self.ae_local_global_engine = Local2GlobalAssimilationEngine(cf)

        # learnable queries
        if cf.ae_local_queries_per_cell:
            s = (self.num_healpix_cells, cf.ae_local_num_queries, cf.ae_global_dim_embed)
            q_cells = torch.rand(s, requires_grad=True) / cf.ae_global_dim_embed
            # add meta data
            q_cells[:, :, -8:-6] = (
                (torch.arange(self.num_healpix_cells) / self.num_healpix_cells)
                .unsqueeze(1)
                .unsqueeze(1)
                .repeat((1, cf.ae_local_num_queries, 2))
            )
            theta, phi = healpy.pix2ang(
                nside=2**self.healpix_level, ipix=torch.arange(self.num_healpix_cells)
            )
            q_cells[:, :, -6:-3] = (
                torch.cos(theta).unsqueeze(1).unsqueeze(1).repeat((1, cf.ae_local_num_queries, 3))
            )
            q_cells[:, :, -3:] = (
                torch.sin(phi).unsqueeze(1).unsqueeze(1).repeat((1, cf.ae_local_num_queries, 3))
            )
            q_cells[:, :, -9] = torch.arange(cf.ae_local_num_queries)
            q_cells[:, :, -10] = torch.arange(cf.ae_local_num_queries)
        else:
            s = (1, cf.ae_local_num_queries, cf.ae_global_dim_embed)
            q_cells = torch.rand(s, requires_grad=True) / cf.ae_global_dim_embed
        self.q_cells = torch.nn.Parameter(q_cells, requires_grad=True)

        # query aggregation engine
        self.ae_aggregation_engine = QueryAggregationEngine(cf, self.num_healpix_cells)

        # global assimilation engine
        self.ae_global_engine = GlobalAssimilationEngine(cf, self.num_healpix_cells)

    def forward(self, model_params, batch):
        """
        Encoder forward
        """

        stream_cell_tokens = checkpoint(
            self.embed_engine, batch, model_params.pe_embed, use_reentrant=False
        )

        tokens_global, posteriors = checkpoint(
            self.assimilate_local, model_params, stream_cell_tokens, batch, use_reentrant=False
        )

        tokens_global = checkpoint(
            self.ae_global_engine,
            tokens_global,
            coords=model_params.rope_coords,
            use_reentrant=False,
        )

        return tokens_global, posteriors

    def interpolate_latents(self, tokens: torch.Tensor) -> (torch.Tensor, torch.Tensor):
        """ "
        TODO
        """

        if self.cf.latent_noise_kl_weight > 0.0:
            tokens, posteriors = self.interpolator_latents.interpolate_with_noise(
                tokens, sampling=self.stage
            )
        else:
            posteriors = torch.zeros((1,), device=tokens.device)

        return tokens, posteriors

    def assimilate_local_project_chunked(
        self, tokens, tokens_global, cell_lens, q_cells_lens, max_tokens_per_cell=None
    ):
        """
        Apply the local assimilation engine and then the
        local-to-global adapter using a chunking in the number of tokens
        to work around to bug in flash attention, the computations is performed in chunks

        max_tokens_per_cell is a host-side upper bound for the per-cell lens (valid for every
        chunk since chunks subset the cells); it is forwarded as flash-attn max_seqlen to
        avoid host-device syncs
        """

        # combined cell lens for all tokens in batch across all input steps
        zero_pad = torch.zeros(1, device=tokens.device, dtype=torch.int32)

        # subdivision factor for required splitting
        clen = self.num_healpix_cells // (2 if self.cf.healpix_level <= 5 else 8)
        tokens_global_unmasked = []
        posteriors = []

        for i in range(cell_lens.shape[0] // clen):
            # make sure we properly catch all elements in last chunk
            i_end = (i + 1) * clen if i < (cell_lens.shape[0] // clen) - 1 else cell_lens.shape[0]
            l0, l1 = (
                (0 if i == 0 else cell_lens[: i * clen].cumsum(0)[-1]),
                cell_lens[:i_end].cumsum(0)[-1],
            )

            toks = tokens[l0:l1]
            # if we have a very sparse input, we may have no tokens in the chunk, toks
            # skip processing of the empty chunk in this case
            # Check if this chunk is empty
            if l0 == l1 or toks.shape[0] == 0:
                continue

            toks_global = tokens_global[i * clen : i_end]
            cell_lens_cur = torch.cat([zero_pad, cell_lens[i * clen : i_end]])
            q_cells_lens_cur = q_cells_lens[: cell_lens_cur.shape[0]]

            # local assimilation model
            toks = self.ae_local_engine(
                toks, cell_lens_cur, use_reentrant=False, max_seqlen=max_tokens_per_cell
            )

            toks, posteriors_c = self.interpolate_latents(toks)
            posteriors += [posteriors_c]

            # create mask for global tokens, without first element (used for padding)
            mask = cell_lens_cur[1:].to(torch.bool)
            toks_global_unmasked = toks_global[mask]
            q_cells_lens_unmasked = torch.cat([zero_pad, q_cells_lens_cur[1:][mask]])
            cell_lens_unmasked = torch.cat([zero_pad, cell_lens_cur[1:][mask]])

            # local to global adapter engine
            toks_global_unmasked = self.ae_local_global_engine(
                toks,
                toks_global_unmasked,
                q_cells_lens_unmasked,
                cell_lens_unmasked,
                max_kv_seqlen=max_tokens_per_cell,
            )

            tokens_global_unmasked += [toks_global_unmasked]

        if len(tokens_global_unmasked) == 0:
            assert False, "Not yet implemented"
        tokens_global_unmasked = torch.cat(tokens_global_unmasked)

        return tokens_global_unmasked, posteriors

    def aggregation_engine_unmasked(
        self,
        tokens_global_unmasked,
        tokens_global_register_class,
        tokens_lens,
        rope_cell_coords=None,
        max_unmasked_cells=None,
    ):
        """
        Aggregation engine on the global latents of unmasked cells

        max_unmasked_cells is a host-side upper bound for the per-sample number of unmasked
        cells; together with the class/register tokens it is forwarded as flash-attn
        max_seqlen to avoid host-device syncs
        """

        zero_pad = torch.zeros(1, device=tokens_global_unmasked.device, dtype=torch.int32)
        num_extra = self.num_class_tokens + self.num_register_tokens

        # permute to use ae_local_num_queries as the batchsize and no_of_tokens
        # as seq len for flash attention
        tokens_global_unmasked = torch.permute(tokens_global_unmasked, [1, 0, 2])

        cell_lens_unflattened = torch.sum(tokens_lens, 2)
        cell_mask = cell_lens_unflattened.to(torch.bool)
        batch_lens = cell_mask.sum(dim=-1).flatten()

        # interleave the per-sample class/register tokens with the packed cell tokens via
        # index assignment; the previous torch.split(..., list(batch_lens)) implementation
        # synced host-device once per sample (and its shape assert once per batch)
        tokens_global_unmasked = interleave_extra_tokens(
            tokens_global_register_class,
            tokens_global_unmasked.squeeze(0),
            batch_lens,
        )

        # Build packed coords matching the interleaved token order
        if rope_cell_coords is not None:
            packed_coords = pack_cell_coords(
                rope_cell_coords,
                cell_mask.flatten(),
                num_extra,
                tokens_global_unmasked.shape[0],
            )
        else:
            packed_coords = None

        batch_lens = batch_lens + (self.num_class_tokens + self.num_register_tokens)
        batch_lens_patched = torch.cat([zero_pad, batch_lens], dim=0)
        max_seqlen = (
            max_unmasked_cells + self.num_class_tokens + self.num_register_tokens
            if max_unmasked_cells is not None
            else None
        )
        tokens_global_unmasked = self.ae_aggregation_engine(
            tokens_global_unmasked,
            batch_lens_patched,
            use_reentrant=False,
            coords=packed_coords,
            max_seqlen=max_seqlen,
        )

        return tokens_global_unmasked

    def assimilate_local(
        self, model_params, tokens: torch.Tensor, batch: ModelBatch
    ) -> torch.Tensor:
        """
        Processes embedded tokens locally and prepares them for the global assimilation

        Args:
            model_params : Query and embedding parameters
            tokens : Input tokens to be processed by local assimilation
            cell_lens : Used to identify range of tokens to use from generated tokens in cell
                embedding
        Returns:
            Tokens for global assimilation
        """

        cell_lens = torch.sum(batch.tokens_lens, 2).flatten()

        num_steps_input = batch.get_num_source_steps()
        rs = num_steps_input * len(batch)

        # create register and latent tokens and prepend to latent spatial tokens
        num_extra_tokens = self.num_register_tokens + self.num_class_tokens
        pos_enc = positional_encoding_harmonic
        tokens_global_register_class = pos_enc(self.q_cells.repeat(rs, num_extra_tokens, 1))

        # TODO: re-enable or remove ae_local_queries_per_cell
        if self.cf.ae_local_queries_per_cell:
            tokens_global = (self.q_cells + model_params.pe_global).repeat(rs, 1, 1)
        else:
            num_tokens = self.num_healpix_cells
            tokens_global = self.q_cells.repeat(num_tokens, 1, 1) + model_params.pe_global
            tokens_global = tokens_global.repeat(rs, 1, 1)

        # apply local assimilation engine and project onto global latent vectors
        tokens_global_unmasked, posteriors = self.assimilate_local_project_chunked(
            tokens,
            tokens_global,
            cell_lens,
            model_params.q_cells_lens,
            max_tokens_per_cell=batch.max_tokens_per_cell,
        )

        # apply aggregation engine on unmasked tokens
        tokens_global_unmasked = self.aggregation_engine_unmasked(
            tokens_global_unmasked,
            tokens_global_register_class,
            batch.tokens_lens,
            rope_cell_coords=model_params.rope_cell_coords,
            max_unmasked_cells=batch.max_unmasked_cells,
        )

        # final processing

        tokens_global = (
            torch.permute(tokens_global, [1, 0, 2])
            .squeeze()
            .reshape(rs, self.num_healpix_cells, -1)
        )
        # TODO, TODO, TODO: do we need this
        tokens_global = torch.cat([tokens_global_register_class, tokens_global], dim=1)

        # create mask from cell lens
        mask_reg_class_tokens = (
            torch.ones(
                self.num_register_tokens + self.num_class_tokens,
                device=tokens_global.device,
            )
            .to(torch.bool)
            .unsqueeze(0)
            .repeat(rs, 1)
        )
        cell_lens_r = cell_lens.unsqueeze(0).reshape(rs, self.num_healpix_cells)
        mask = torch.cat([mask_reg_class_tokens, cell_lens_r.to(torch.bool)], dim=1)

        # fill empty tensor using mask for positions of unmasked tokens
        tokens_global[mask] = tokens_global_unmasked.to(tokens_global.dtype)

        # recover batch dimension and build global token list
        num_tokens_tot = self.num_healpix_cells + self.num_register_tokens + self.num_class_tokens
        q_c_shape = self.q_cells.shape
        tokens_global = (
            tokens_global.reshape([rs, num_tokens_tot, q_c_shape[-2], q_c_shape[-1]])
            #  removing this line because else they get added twice? + model_params.pe_global
        ).flatten(1, 2)

        return tokens_global, posteriors

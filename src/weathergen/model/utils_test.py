# (C) Copyright 2025 WeatherGenerator contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import pytest

from weathergen.model.utils import get_block_unembed_dim


@pytest.mark.parametrize(
    ("num_tokens", "dim_out", "num_channels", "expected"),
    [(1, 1024, 86, 11), (1, 86, 86, 1), (2, 64, 86, 1), (1, 32, 10, 3)],
)
def test_block_unembed_dim(num_tokens, dim_out, num_channels, expected):
    """Width per channel is (num_tokens * dim_out) // num_channels."""
    assert (
        get_block_unembed_dim(num_tokens, dim_out, num_channels, "StreamEmbedder_ERA5") == expected
    )


@pytest.mark.parametrize(
    ("num_tokens", "dim_out", "num_channels", "min_dim_out"),
    [(1, 32, 86, 86), (1, 85, 86, 86), (2, 42, 86, 43)],
)
def test_block_unembed_dim_raises_without_columns(num_tokens, dim_out, num_channels, min_dim_out):
    """A width of 0 per channel raises, names the stream and the smallest width that works."""
    with pytest.raises(ValueError, match=f"^StreamEmbedder_ERA5: .* at least {min_dim_out},"):
        get_block_unembed_dim(num_tokens, dim_out, num_channels, "StreamEmbedder_ERA5")

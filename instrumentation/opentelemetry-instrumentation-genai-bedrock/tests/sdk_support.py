# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Feature checks for the installed botocore, used to gate tests."""

import botocore.session
import pytest


def _converse_supports_output_config() -> bool:
    model = botocore.session.get_session().get_service_model("bedrock-runtime")
    return (
        "outputConfig" in model.operation_model("Converse").input_shape.members
    )


# Older botocore releases reject outputConfig client side, before Stubber can
# return its response, so only the structured output cases are skipped there.
requires_output_config = pytest.mark.skipif(
    not _converse_supports_output_config(),
    reason="installed botocore does not support outputConfig on Converse",
)

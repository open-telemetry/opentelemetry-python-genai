# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Metric inspection helpers for GenAI instrumentation tests."""

from __future__ import annotations

from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from opentelemetry.util.types import AttributeValue


def collect_metric_attributes(
    metric_reader: InMemoryMetricReader,
) -> dict[str, list[tuple[str, dict[str, AttributeValue]]]]:
    """Collect metric data-point attributes grouped by metric name and scope."""
    metrics_data = metric_reader.get_metrics_data()
    assert metrics_data is not None
    by_name: dict[str, list[tuple[str, dict[str, AttributeValue]]]] = {}
    for resource_metrics in metrics_data.resource_metrics:
        for scope_metrics in resource_metrics.scope_metrics:
            scope_name = scope_metrics.scope.name
            for metric in scope_metrics.metrics:
                points = by_name.setdefault(metric.name, [])
                for point in metric.data.data_points:
                    points.append((scope_name, dict(point.attributes or {})))
    return by_name

"""Render support-ticket-friendly text from public or legacy JSON reports."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any


def _mapping(value: Any) -> dict[str, Any]:
    return dict(value) if isinstance(value, Mapping) else {}


def _value(value: Any) -> str:
    if value is None or value == "":
        return "unknown"
    if isinstance(value, list):
        return ", ".join(str(item) for item in value) if value else "none"
    if isinstance(value, Mapping):
        return json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            allow_nan=False,
        )
    return str(value)


def _digest_value(value: Any) -> str | None:
    digest = _mapping(value)
    if not digest.get("value"):
        return None
    algorithm = str(digest.get("algorithm") or "digest")
    return f"{algorithm}:{digest['value']}"


def _internal_report(report: Mapping[str, Any]) -> dict[str, Any]:
    extensions = _mapping(report.get("extensions"))
    return _mapping(extensions.get("internal"))


def _render_public(report: Mapping[str, Any]) -> str:
    decision = _mapping(report.get("decision"))
    assessment = _mapping(report.get("assessment"))
    request = _mapping(report.get("request"))
    options = _mapping(request.get("options"))
    model = _mapping(report.get("model"))
    quant = _mapping(model.get("quantization"))
    config_summary = _mapping(model.get("config_summary"))
    tensor_summary = _mapping(config_summary.get("tensor_summary"))
    environment = _mapping(report.get("environment"))
    devices = [
        _mapping(item)
        for item in environment.get("gpu_devices") or []
        if isinstance(item, Mapping)
    ]
    components = {
        str(item.get("name")): item
        for raw in environment.get("software_components") or []
        if (item := _mapping(raw)).get("name")
    }
    internal = _internal_report(report)
    internal_model = _mapping(internal.get("model"))
    internal_source = _mapping(internal_model.get("source"))

    gpu_models = [item.get("model") for item in devices if item.get("model")]
    gpu_memory = [
        f"{float(item['memory_gib']):g} GiB"
        for item in devices
        if isinstance(item.get("memory_gib"), (int, float))
    ]
    probe_requested = bool(options.get("probe_hardware"))
    probe_text = (
        "executed"
        if devices
        else "requested but unavailable"
        if probe_requested
        else "not executed"
    )

    def component_version(name: str) -> Any:
        return _mapping(components.get(name)).get("version")

    lines = [
        "MetaX Model Preflight",
        "=" * 72,
        f"Final decision: {_value(decision.get('final_decision') or decision.get('status'))}",
        f"Legacy status:  {_value(decision.get('status'))}",
        f"Production use: {'blocked' if decision.get('deployable') is False else 'not certified'}",
        f"Summary:       {_value(decision.get('summary'))}",
        f"Report ID:     {_value(report.get('report_id'))}",
        f"Generated:     {_value(report.get('generated_at'))}",
        f"Execution mode: {_value(request.get('mode'))}",
        "",
        "Model",
        "-" * 72,
        f"Requested:     {_value(request.get('model_input') or model.get('source'))}",
        f"Resolved path: {_value(internal_source.get('root'))}",
        f"Revision:      {_value(model.get('resolved_revision'))}",
        f"Architecture:  {_value(model.get('architecture'))}",
        f"Quantization:  {_value(quant.get('algorithm'))}",
        f"Bits/group:    {_value(quant.get('bits'))} / {_value(quant.get('group_size'))}",
        f"Weight shards: {_value(len(model.get('files') or []))}",
        f"Tensor count:  {_value(tensor_summary.get('tensor_count'))}",
        f"Structure hash:{_value(_digest_value(model.get('structure_fingerprint')))}",
        "",
        "MetaX environment",
        "-" * 72,
        f"Environment:   {_value(environment.get('probe_status'))}",
        f"GPU probe:     {probe_text}",
        f"GPU model(s):  {_value(gpu_models)}",
        f"GPU memory:    {_value(gpu_memory)}",
        f"Driver/MACA:   {_value(component_version('driver'))} / "
        f"{_value(component_version('maca'))}",
        f"PyTorch:       {_value(component_version('torch'))}",
        f"vLLM:          {_value(component_version('vllm'))}",
        f"vLLM-MetaX:    {_value(component_version('vllm_metax'))}",
        f"mcoplib:       {_value(component_version('mcoplib'))}",
        "",
        "Stage results",
        "-" * 72,
    ]
    for name in (
        "static_model",
        "environment_match",
        "capability_match",
        "runtime_smoke_eager",
        "runtime_default_path",
    ):
        lines.append(f"[{_value(assessment.get(name)):11}] {name}")
    lines.append("")
    public_stages = _mapping(report.get("stages"))
    for name in ("static_model", "environment", "capability_match", "runtime"):
        stage = _mapping(public_stages.get(name))
        lines.append(
            f"[{str(stage.get('status') or 'UNKNOWN'):7}] {name:18} "
            f"({stage.get('reason_code', 'unknown')}) - {stage.get('summary', '')}"
        )

    failed = [
        _mapping(item)
        for item in report.get("findings") or []
        if _mapping(item).get("status") in {"FAIL", "UNKNOWN"}
    ]
    lines.extend(("", "Actionable findings", "-" * 72))
    if not failed:
        lines.append("No FAIL or UNKNOWN findings.")
    for item in failed:
        lines.append(
            f"[{str(item.get('status') or 'UNKNOWN'):7}] "
            f"{item.get('rule_id', '?')}: {item.get('message', '')}"
        )
        details = _mapping(item.get("details"))
        detail_text = details.get("text")
        if detail_text:
            lines.append(f"  Detail: {detail_text}")
        if item.get("remediation"):
            lines.append(f"  Next:   {item['remediation']}")

    validity = _mapping(report.get("validity"))
    staleness = _mapping(validity.get("staleness_inputs"))
    lines.extend(
        (
            "",
            "Evidence validity",
            "-" * 72,
            f"State:          {_value(validity.get('status'))}",
            f"Reason:         {_value(validity.get('reason'))}",
            f"Model key:      "
            f"{_value(_digest_value(staleness.get('model_fingerprint')))}",
            f"Capability key: "
            f"{_value(_digest_value(staleness.get('capability_digest')))}",
            "Recheck after changing the model, driver, MACA, PyTorch, "
            "vLLM-MetaX, mcoplib, capability manifest, or rules.",
            "",
        )
    )
    return "\n".join(lines)


def _render_legacy(report: Mapping[str, Any]) -> str:
    model = _mapping(report.get("model"))
    source = _mapping(model.get("source"))
    quant = _mapping(model.get("quantization"))
    environment = _mapping(report.get("environment"))
    hardware = _mapping(environment.get("hardware"))
    software = _mapping(environment.get("software"))
    lines = [
        "MetaX Model Preflight",
        "=" * 72,
        f"Verdict:       {_value(report.get('status'))}",
        f"Summary:       {_value(report.get('summary'))}",
        f"Report ID:     {_value(report.get('report_id'))}",
        f"Generated:     {_value(report.get('generated_at'))}",
        f"Execution mode: {_value(report.get('execution_mode'))}",
        "",
        "Model",
        "-" * 72,
        f"Requested:     {_value(source.get('requested'))}",
        f"Resolved path: {_value(source.get('root'))}",
        f"Revision:      {_value(source.get('resolved_revision'))}",
        f"Architecture:  {_value(model.get('architecture'))}",
        f"Quantization:  {_value(quant.get('family') or quant.get('method'))}",
        f"Bits/group:    {_value(quant.get('bits'))} / {_value(quant.get('group_size'))}",
        f"Weight shards: "
        f"{_value((_mapping(model.get('tensor_summary'))).get('tensor_count'))} tensors",
        f"Structure hash:"
        f"{_value((_mapping(model.get('fingerprints'))).get('weight_structure'))}",
        "",
        "MetaX environment",
        "-" * 72,
        f"GPU probe:     "
        f"{'executed' if hardware.get('probe_executed') else 'not executed'}",
        f"GPU model(s):  {_value(hardware.get('gpu_models'))}",
        f"GPU memory:    {_value(hardware.get('gpu_memory_total_mib'))} MiB",
        f"Driver/MACA:   {_value(hardware.get('driver_version'))} / "
        f"{_value(hardware.get('maca_version'))}",
        f"PyTorch:       {_value(software.get('torch'))}",
        f"vLLM:          {_value(software.get('vllm'))}",
        f"vLLM-MetaX:    {_value(software.get('vllm_metax'))}",
        f"mcoplib:       {_value(software.get('mcoplib'))}",
        "",
        "Stage results",
        "-" * 72,
    ]
    for raw_stage in report.get("stages") or []:
        stage = _mapping(raw_stage)
        executed = "executed" if stage.get("executed") else "not executed"
        lines.append(
            f"[{str(stage.get('status') or 'UNKNOWN'):7}] "
            f"{str(stage.get('name') or '?'):12} "
            f"({executed}) - {stage.get('summary', '')}"
        )

    failed = [
        _mapping(item)
        for item in report.get("findings") or []
        if _mapping(item).get("status") in {"FAIL", "UNKNOWN"}
    ]
    lines.extend(("", "Actionable findings", "-" * 72))
    if not failed:
        lines.append("No FAIL or UNKNOWN findings.")
    for item in failed:
        lines.append(
            f"[{str(item.get('status') or 'UNKNOWN'):7}] "
            f"{item.get('rule_id', '?')}: {item.get('summary', '')}"
        )
        if item.get("details"):
            lines.append(f"  Detail: {item['details']}")
        if item.get("suggestion"):
            lines.append(f"  Next:   {item['suggestion']}")

    validity = _mapping(report.get("validity"))
    lines.extend(
        (
            "",
            "Evidence validity",
            "-" * 72,
            f"State:          {_value(validity.get('status'))}",
            f"Fingerprint:    {_value(validity.get('fingerprint'))}",
            "Recheck after changing the model, driver, MACA, PyTorch, "
            "vLLM-MetaX, mcoplib, capability manifest, or rules.",
            "",
        )
    )
    return "\n".join(lines)


def render_text_report(report: Mapping[str, Any]) -> str:
    """Render a report loaded directly from JSON or the legacy internal shape."""

    if isinstance(report.get("stages"), Mapping) and isinstance(
        report.get("decision"), Mapping
    ):
        return _render_public(report)
    return _render_legacy(report)

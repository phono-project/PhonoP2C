"""W8A8 PT2E conversion, XNNPACK lowering and package task."""

from pathlib import Path

import torch
from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner
from executorch.exir import EdgeProgramManager, to_edge_transform_and_lower
from executorch.exir.capture._config import ExecutorchBackendConfig
from executorch.exir.passes import MemoryPlanningPass
from hydra.utils import to_absolute_path
from omegaconf import DictConfig


def prepare_exported(
    exported_module,
    example_kwargs,
    dynamic_shapes,
):
    from executorch.backends.xnnpack.quantizer.xnnpack_quantizer import (
        XNNPACKQuantizer,
        get_symmetric_quantization_config,
    )
    from torchao.quantization.pt2e.quantize_pt2e import convert_pt2e, prepare_pt2e

    quantizer = XNNPACKQuantizer()
    quantizer.set_global(
        get_symmetric_quantization_config(is_per_channel=True, is_dynamic=True)
    )
    quantizer.set_filter_function(
        lambda node: (
            not (
                node.target == torch.ops.aten.linear.default
                and getattr(node.args[1], "op", None) not in {"placeholder", "get_attr"}
            )
        )
    )

    prepared = prepare_pt2e(exported_module, quantizer)
    # torchao dynamic quantization still needs a representative forward to
    # initialize the prepared graph before convert_pt2e is called.
    with torch.no_grad():
        prepared(**example_kwargs)
    quantized = convert_pt2e(prepared)

    quantized_exported = torch.export.export(
        quantized,
        args=(),
        kwargs=example_kwargs,
        dynamic_shapes=dynamic_shapes,
        strict=True,
    )

    return quantized_exported


def lower_and_save(programs, save_path: Path, alloc_graph_input: bool):
    """Lower one or more named graphs into a single ExecuTorch program."""
    # Lower independently before EdgeProgramManager composes the multi-method
    # PTE, preserving shared-constant deduplication.
    lowered_methods = {}
    for name, program in programs.items():
        single = to_edge_transform_and_lower(
            program,
            partitioner=[XnnpackPartitioner()],
        )
        lowered_methods[name] = next(iter(single._edge_programs.values()))
    edge_program = EdgeProgramManager(lowered_methods)
    executorch_program = edge_program.to_executorch(
        ExecutorchBackendConfig(
            memory_planning_pass=MemoryPlanningPass(
                alloc_graph_input=alloc_graph_input
            ),
        )
    )

    with save_path.open("wb") as f:
        executorch_program.write_to_file(f)
    print(f"Saved {save_path.name} to {save_path}")


def _collect_ops_metadata(pte_path):
    """Return (sorted unique op names, {op: [kernel keys]}) for one .pte file.

    The kernel keys carry the exact dtype/dim-order variants the model invokes,
    which is what ExecuTorch's dtype-selective build consumes.
    """
    from executorch.codegen.tools.gen_oplist import (
        _get_kernel_metadata_for_model,
        _get_operators,
    )

    ops = sorted(set(_get_operators(pte_path)))
    metadata = _get_kernel_metadata_for_model(pte_path)
    return ops, metadata


def _dump_ops_manifest(ops, metadata, model_name, path):
    """Write one manifest in ExecuTorch's selected_operators.yaml format."""
    import yaml
    from torchgen.selective_build.operator import SelectiveBuildOperator

    operators = {}
    for op_name in ops:
        op = SelectiveBuildOperator.from_yaml_dict(
            op_name,
            {
                "is_root_operator": True,
                "is_used_for_training": True,
                "include_all_overloads": False,
                "debug_info": [model_name],
            },
        )
        operators[op_name] = op.to_dict()

    output = {
        "operators": operators,
        "custom_classes": [],
        "build_features": [],
        "include_all_non_op_selectives": False,
        "include_all_operators": False,
        "kernel_metadata": {},
        "et_kernel_metadata": metadata,
    }
    with open(path, "wb") as f:
        f.write(yaml.safe_dump(output, default_flow_style=False).encode("utf-8"))


def run_export(task_cfg: DictConfig):
    from types import SimpleNamespace

    from .package import generate

    def path(name):
        return Path(to_absolute_path(str(task_cfg[name])))

    generate(
        SimpleNamespace(
            kind="model",
            options=dict(task_cfg.get("options", {})),
            output=path("output_dir"),
            checkpoint=path("checkpoint_dir"),
            segment_package=path("segment_package"),
            vocabs=path("vocabs"),
            metadata=path("metadata"),
        )
    )

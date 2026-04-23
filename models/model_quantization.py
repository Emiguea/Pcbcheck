import torch
import torch.nn as nn
from typing import Dict, List, Tuple, Optional, Any, Callable
from dataclasses import dataclass, field
from pathlib import Path
import warnings
import os


@dataclass
class QuantizationConfig:
    quant_type: str = 'int8'
    backend: str = 'onnxruntime'
    opset_version: int = 13
    dynamic_axes: bool = True
    simplify: bool = True
    calibration_method: str = 'minmax'
    num_calibration_samples: int = 100
    
    tensorrt_fp16: bool = True
    tensorrt_int8: bool = False
    tensorrt_workspace_size: int = 1 << 30
    
    openvino_precision: str = 'FP16'


@dataclass
class ExportResult:
    success: bool
    output_path: str = ''
    model_size_mb: float = 0.0
    metadata: Dict = field(default_factory=dict)
    error_message: str = ''


class ModelExporter:
    def __init__(
        self,
        model: nn.Module,
        config: QuantizationConfig = None,
        device: Optional[str] = None
    ):
        self.model = model
        self.config = config or QuantizationConfig()
        
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        self.model.to(self.device)
        self.model.eval()
    
    def export_onnx(
        self,
        output_path: str,
        input_size: Tuple[int, int] = (640, 640),
        batch_size: int = 1,
        dynamic_batch: bool = True
    ) -> ExportResult:
        try:
            dummy_input = torch.randn(
                batch_size, 3, input_size[0], input_size[1]
            ).to(self.device)
            
            dynamic_axes = None
            if self.config.dynamic_axes or dynamic_batch:
                dynamic_axes = {
                    'images': {0: 'batch'},
                    'output': {0: 'batch'},
                }
            
            with torch.no_grad():
                torch.onnx.export(
                    self.model,
                    dummy_input,
                    output_path,
                    export_params=True,
                    opset_version=self.config.opset_version,
                    do_constant_folding=True,
                    input_names=['images'],
                    output_names=['output'],
                    dynamic_axes=dynamic_axes,
                    verbose=False
                )
            
            if self.config.simplify:
                self._simplify_onnx(output_path)
            
            model_size = os.path.getsize(output_path) / (1024 * 1024)
            
            return ExportResult(
                success=True,
                output_path=output_path,
                model_size_mb=model_size,
                metadata={
                    'input_size': input_size,
                    'opset_version': self.config.opset_version,
                    'simplified': self.config.simplified if hasattr(self.config, 'simplified') else self.config.simplify
                }
            )
        
        except Exception as e:
            return ExportResult(
                success=False,
                error_message=str(e)
            )
    
    def _simplify_onnx(self, onnx_path: str) -> bool:
        try:
            import onnx
            from onnxsim import simplify
            
            model = onnx.load(onnx_path)
            
            model_simp, check = simplify(model)
            
            if check:
                onnx.save(model_simp, onnx_path)
                return True
            else:
                warnings.warn("ONNX simplification check failed")
                return False
        
        except ImportError:
            warnings.warn("onnxsim not installed, skipping simplification")
            return False
        except Exception as e:
            warnings.warn(f"ONNX simplification failed: {e}")
            return False
    
    def export_torchscript(
        self,
        output_path: str,
        input_size: Tuple[int, int] = (640, 640),
        batch_size: int = 1
    ) -> ExportResult:
        try:
            dummy_input = torch.randn(
                batch_size, 3, input_size[0], input_size[1]
            ).to(self.device)
            
            with torch.no_grad():
                traced_model = torch.jit.trace(self.model, dummy_input)
            
            traced_model.save(output_path)
            
            model_size = os.path.getsize(output_path) / (1024 * 1024)
            
            return ExportResult(
                success=True,
                output_path=output_path,
                model_size_mb=model_size,
                metadata={
                    'input_size': input_size,
                    'batch_size': batch_size
                }
            )
        
        except Exception as e:
            return ExportResult(
                success=False,
                error_message=str(e)
            )


class PostTrainingQuantizer:
    def __init__(
        self,
        model: nn.Module,
        config: QuantizationConfig = None,
        device: Optional[str] = None
    ):
        self.model = model
        self.config = config or QuantizationConfig()
        
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        self.model.to(self.device)
        self.model.eval()
    
    def quantize_dynamic(
        self,
        dtype: torch.dtype = torch.qint8
    ) -> nn.Module:
        try:
            quantized_model = torch.quantization.quantize_dynamic(
                self.model,
                {nn.Linear, nn.Conv2d},
                dtype=dtype
            )
            return quantized_model
        
        except Exception as e:
            warnings.warn(f"Dynamic quantization failed: {e}")
            return self.model
    
    def quantize_static(
        self,
        calibration_loader,
        num_samples: int = 100
    ) -> nn.Module:
        try:
            qconfig = torch.quantization.get_default_qconfig('fbgemm')
            
            model_to_quantize = self.model.to('cpu')
            model_to_quantize.eval()
            
            model_to_quantize.qconfig = qconfig
            
            model_prepared = torch.quantization.prepare(model_to_quantize, inplace=False)
            
            with torch.no_grad():
                sample_count = 0
                for batch in calibration_loader:
                    if isinstance(batch, (list, tuple)):
                        images = batch[0]
                    else:
                        images = batch
                    
                    images = images.to('cpu')
                    
                    model_prepared(images)
                    
                    sample_count += 1
                    if sample_count >= num_samples:
                        break
            
            quantized_model = torch.quantization.convert(model_prepared, inplace=False)
            
            return quantized_model.to(self.device)
        
        except Exception as e:
            warnings.warn(f"Static quantization failed: {e}")
            return self.model


class TensorRTConverter:
    def __init__(self, config: QuantizationConfig = None):
        self.config = config or QuantizationConfig()
    
    def convert(
        self,
        onnx_path: str,
        output_path: str,
        input_size: Tuple[int, int] = (640, 640),
        batch_size: int = 1
    ) -> ExportResult:
        try:
            import tensorrt as trt
            
            TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
            
            builder = trt.Builder(TRT_LOGGER)
            network = builder.create_network(
                1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
            )
            parser = trt.OnnxParser(network, TRT_LOGGER)
            
            with open(onnx_path, 'rb') as model:
                if not parser.parse(model.read()):
                    for error in range(parser.num_errors):
                        print(parser.get_error(error))
                    return ExportResult(
                        success=False,
                        error_message='ONNX parsing failed'
                    )
            
            config = builder.create_builder_config()
            config.max_workspace_size = self.config.tensorrt_workspace_size
            
            if self.config.tensorrt_fp16:
                config.set_flag(trt.BuilderFlag.FP16)
            
            if self.config.tensorrt_int8:
                config.set_flag(trt.BuilderFlag.INT8)
            
            profile = builder.create_optimization_profile()
            input_name = network.get_input(0).name
            profile.set_shape(
                input_name,
                min=(1, 3, input_size[0], input_size[1]),
                opt=(batch_size, 3, input_size[0], input_size[1]),
                max=(32, 3, input_size[0], input_size[1])
            )
            config.add_optimization_profile(profile)
            
            engine = builder.build_engine(network, config)
            
            if engine is None:
                return ExportResult(
                    success=False,
                    error_message='TensorRT engine build failed'
                )
            
            with open(output_path, 'wb') as f:
                f.write(engine.serialize())
            
            model_size = os.path.getsize(output_path) / (1024 * 1024)
            
            return ExportResult(
                success=True,
                output_path=output_path,
                model_size_mb=model_size,
                metadata={
                    'input_size': input_size,
                    'batch_size': batch_size,
                    'fp16': self.config.tensorrt_fp16,
                    'int8': self.config.tensorrt_int8
                }
            )
        
        except ImportError:
            return ExportResult(
                success=False,
                error_message='TensorRT not installed'
            )
        except Exception as e:
            return ExportResult(
                success=False,
                error_message=str(e)
            )


class OpenVINOConverter:
    def __init__(self, config: QuantizationConfig = None):
        self.config = config or QuantizationConfig()
    
    def convert(
        self,
        onnx_path: str,
        output_dir: str,
        input_size: Tuple[int, int] = (640, 640),
        model_name: str = 'model'
    ) -> ExportResult:
        try:
            from openvino.tools.mo import main as mo_main
            import sys
            
            output_path = Path(output_dir)
            output_path.mkdir(parents=True, exist_ok=True)
            
            input_shape_str = f"[1,3,{input_size[0]},{input_size[1]}]"
            
            argv = [
                'mo',
                '--input_model', onnx_path,
                '--output_dir', str(output_path),
                '--model_name', model_name,
                '--input_shape', input_shape_str,
                '--data_type', self.config.openvino_precision,
                '--scale', '255',
            ]
            
            original_argv = sys.argv
            sys.argv = argv
            
            try:
                mo_main()
            finally:
                sys.argv = original_argv
            
            xml_path = output_path / f"{model_name}.xml"
            bin_path = output_path / f"{model_name}.bin"
            
            if not xml_path.exists() or not bin_path.exists():
                return ExportResult(
                    success=False,
                    error_message='OpenVINO conversion failed'
                )
            
            model_size = (xml_path.stat().st_size + bin_path.stat().st_size) / (1024 * 1024)
            
            return ExportResult(
                success=True,
                output_path=str(output_path),
                model_size_mb=model_size,
                metadata={
                    'input_size': input_size,
                    'precision': self.config.openvino_precision,
                    'xml_path': str(xml_path),
                    'bin_path': str(bin_path)
                }
            )
        
        except ImportError:
            return ExportResult(
                success=False,
                error_message='OpenVINO not installed'
            )
        except Exception as e:
            return ExportResult(
                success=False,
                error_message=str(e)
            )


def get_quantization_comparison() -> Dict:
    return {
        'FP32': {
            'description': 'Original model with full precision',
            'model_size': '100%',
            'speed': 'Baseline',
            'accuracy': '100%',
            'use_case': 'Training, validation, high-accuracy deployment'
        },
        'FP16': {
            'description': 'Half-precision floating point',
            'model_size': '50%',
            'speed': '~1.5-2x faster',
            'accuracy': '~99%',
            'use_case': 'GPU deployment, TensorRT/OpenVINO optimization'
        },
        'INT8': {
            'description': '8-bit integer quantization',
            'model_size': '25%',
            'speed': '~2-4x faster',
            'accuracy': '~97-99%',
            'use_case': 'Edge deployment, CPU inference, TensorRT/OpenVINO calibration'
        },
    }


def print_export_guide():
    print("=" * 80)
    print("Model Export and Quantization Guide")
    print("=" * 80)
    print()
    print("Export Formats:")
    print("  1. ONNX:")
    print("     - Universal format for deployment")
    print("     - Can be converted to TensorRT, OpenVINO, TensorFlow Lite")
    print("     - Recommended for cross-platform deployment")
    print()
    print("  2. TorchScript:")
    print("     - PyTorch native format")
    print("     - Good for C++ deployment")
    print("     - Supports both tracing and scripting")
    print()
    print("Optimization Frameworks:")
    print("  1. TensorRT (NVIDIA):")
    print("     - Best for NVIDIA GPU deployment")
    print("     - Supports FP16 and INT8 quantization")
    print("     - Expected speedup: 2-5x")
    print()
    print("  2. OpenVINO (Intel):")
    print("     - Best for Intel CPU/GPU/VPU deployment")
    print("     - Supports FP16 and INT8 quantization")
    print("     - Expected speedup: 1.5-3x")
    print()
    print("Quantization Options:")
    print("-" * 80)
    print(f"{'Precision':<10} {'Size':<10} {'Speed':<15} {'Accuracy':<15} {'Use Case'}")
    print("-" * 80)
    print(f"{'FP32':<10} {'100%':<10} {'Baseline':<15} {'100%':<15} {'Training, validation'}")
    print(f"{'FP16':<10} {'50%':<10} {'~1.5-2x':<15} {'~99%':<15} {'GPU deployment'}")
    print(f"{'INT8':<10} {'25%':<10} {'~2-4x':<15} {'~97-99%':<15} {'Edge deployment'}")
    print("=" * 80)
    print()
    print("Recommended Workflow:")
    print("  1. Train model in FP32")
    print("  2. Export to ONNX")
    print("  3. Convert to optimized format:")
    print("     - TensorRT for NVIDIA GPU")
    print("     - OpenVINO for Intel hardware")
    print("  4. (Optional) Apply INT8 quantization with calibration")
    print("=" * 80)


def export_model_pipeline(
    model: nn.Module,
    output_dir: str,
    model_name: str = 'yolov5',
    input_size: Tuple[int, int] = (640, 640),
    batch_size: int = 1,
    export_onnx: bool = True,
    export_torchscript: bool = True,
    convert_tensorrt: bool = False,
    convert_openvino: bool = False
) -> Dict[str, ExportResult]:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    results = {}
    
    config = QuantizationConfig()
    exporter = ModelExporter(model, config)
    
    if export_onnx:
        onnx_path = str(output_path / f"{model_name}.onnx")
        result = exporter.export_onnx(onnx_path, input_size, batch_size)
        results['onnx'] = result
        
        if result.success and convert_tensorrt:
            trt_converter = TensorRTConverter(config)
            trt_path = str(output_path / f"{model_name}.trt")
            trt_result = trt_converter.convert(onnx_path, trt_path, input_size, batch_size)
            results['tensorrt'] = trt_result
        
        if result.success and convert_openvino:
            ov_converter = OpenVINOConverter(config)
            ov_result = ov_converter.convert(onnx_path, str(output_path), input_size, model_name)
            results['openvino'] = ov_result
    
    if export_torchscript:
        ts_path = str(output_path / f"{model_name}.pt")
        result = exporter.export_torchscript(ts_path, input_size, batch_size)
        results['torchscript'] = result
    
    return results

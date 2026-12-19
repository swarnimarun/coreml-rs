"""Generate compact, deterministic CoreML integration test fixtures (coremltools 9.0).

All fixtures are synthetic (no proprietary weights) and small so they compile fast.
Run via:
    uv run --offline --no-project --with coremltools python gen_fixtures_v2.py [OUT_DIR]
"""

from pathlib import Path
import shutil
import sys
import numpy as np
import coremltools as ct
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import get_new_symbol, types
from coremltools.models.utils import MultiFunctionDescriptor, save_multifunction
from coremltools.proto import FeatureTypes_pb2, Model_pb2

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "out"


def reset_out(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def save_proto(name: str, model: Model_pb2.Model) -> Path:
    dest = OUT / f"{name}.mlmodel"
    dest.write_bytes(model.SerializeToString(deterministic=True))
    return dest


def gen_nn_affine_f64() -> None:
    m = Model_pb2.Model()
    m.specificationVersion = 4
    m.description.metadata.shortDescription = "Synthetic deterministic f64 affine: y = 2*x + 1"
    m.description.metadata.userDefined["fixture_kind"] = "affine_f64"
    for coll, fname in ((m.description.input, "x"), (m.description.output, "y")):
        f = coll.add()
        f.name = fname
        f.type.multiArrayType.shape.append(4)
        f.type.multiArrayType.dataType = FeatureTypes_pb2.ArrayFeatureType.DOUBLE
    m.neuralNetwork.arrayInputShapeMapping = 1
    layer = m.neuralNetwork.layers.add()
    layer.name = "affine"
    layer.input.append("x")
    layer.output.append("y")
    layer.activation.linear.alpha = 2.0
    layer.activation.linear.beta = 1.0
    save_proto("affine_f64", m)


def gen_nn_affine_f32() -> None:
    m = Model_pb2.Model()
    m.specificationVersion = 4
    m.description.metadata.shortDescription = "Synthetic deterministic f32 affine: y = 2*x + 1, z = -x"
    m.description.metadata.userDefined["fixture_kind"] = "affine_f32"
    for coll, names in ((m.description.input, ["x"]), (m.description.output, ["y", "z"])):
        for fname in names:
            f = coll.add()
            f.name = fname
            f.type.multiArrayType.shape.append(4)
            f.type.multiArrayType.dataType = FeatureTypes_pb2.ArrayFeatureType.FLOAT32
    m.neuralNetwork.arrayInputShapeMapping = 1
    for fname, alpha, beta in (("y", 2.0, 1.0), ("z", -1.0, 0.0)):
        layer = m.neuralNetwork.layers.add()
        layer.name = fname
        layer.input.append("x")
        layer.output.append(fname)
        layer.activation.linear.alpha = alpha
        layer.activation.linear.beta = beta
    save_proto("affine_f32", m)


def gen_mlprog_affine_f16() -> None:
    @mb.program(
        input_specs=[mb.TensorSpec(shape=(1, 4), dtype=types.fp16)],
        opset_version=ct.target.iOS16,
    )
    def prog(x):
        two = mb.const(val=np.float16(2.0), name="two")
        one = mb.const(val=np.float16(1.0), name="one")
        return mb.add(x=mb.mul(x=x, y=two), y=one, name="y")

    mlm = ct.convert(prog, convert_to="mlprogram", minimum_deployment_target=ct.target.iOS16)
    mlm.short_description = "Synthetic f16 affine (also yields padded strides on unbacked output)"
    mlm.user_defined_metadata["fixture_kind"] = "affine_f16"
    mlm.save(str(OUT / "affine_f16.mlpackage"))


def gen_mlprog_add_i32() -> None:
    @mb.program(
        input_specs=[mb.TensorSpec(shape=(4,), dtype=types.int32)],
        opset_version=ct.target.iOS16,
    )
    def prog(x):
        c = mb.const(val=np.array([1, 2, 3, 4], dtype=np.int32), name="c")
        return mb.add(x=x, y=c, name="y")

    mlm = ct.convert(prog, convert_to="mlprogram", minimum_deployment_target=ct.target.iOS16)
    mlm.short_description = "Synthetic i32 add: y = x + [1,2,3,4]"
    mlm.save(str(OUT / "add_i32.mlpackage"))


def gen_mlprog_add_i8() -> None:
    # CoreML added MLMultiArrayDataTypeInt8 in macOS 26 / iOS 26.
    # MIL `add` accepts fp16/fp32/int32, so widen int8 -> int32 -> add -> int8.
    @mb.program(
        input_specs=[mb.TensorSpec(shape=(4,), dtype=types.int8)],
        opset_version=ct.target.iOS26,
    )
    def prog(x):
        x32 = mb.cast(x=x, dtype="int32")
        c = mb.const(val=np.array([1, 2, -1, 0], dtype=np.int32), name="c")
        y32 = mb.add(x=x32, y=c)
        return mb.cast(x=y32, dtype="int8", name="y")

    mlm = ct.convert(
        prog,
        inputs=[ct.TensorType(name="x", shape=(4,), dtype=np.int8)],
        outputs=[ct.TensorType(name="y", dtype=np.int8)],
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.iOS26,
    )
    mlm.short_description = "Synthetic int8 add (macOS 26+)"
    mlm.save(str(OUT / "add_i8.mlpackage"))


def gen_mlprog_mixed_io() -> None:
    @mb.program(
        input_specs=[
            mb.TensorSpec(shape=(4,), dtype=types.fp32),
            mb.TensorSpec(shape=(4,), dtype=types.int32),
        ],
        opset_version=ct.target.iOS16,
    )
    def prog(x, s):
        s_f32 = mb.cast(x=s, dtype="fp32")
        y = mb.add(x=x, y=s_f32, name="y")
        two = mb.const(val=np.int32(2), name="two")
        idx = mb.mul(x=s, y=two, name="idx")
        h = mb.cast(x=x, dtype="fp16", name="h")
        return y, idx, h

    mlm = ct.convert(
        prog,
        inputs=[
            ct.TensorType(name="x", shape=(4,), dtype=np.float32),
            ct.TensorType(name="s", shape=(4,), dtype=np.int32),
        ],
        outputs=[
            ct.TensorType(name="y", dtype=np.float32),
            ct.TensorType(name="idx", dtype=np.int32),
            ct.TensorType(name="h", dtype=np.float16),
        ],
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.iOS16,
    )
    mlm.short_description = "Mixed I/O: (f32, i32) -> (f32, i32, f16)"
    mlm.save(str(OUT / "mixed_io.mlpackage"))


def gen_dynamic_batch_range() -> None:
    b = get_new_symbol()

    @mb.program(
        input_specs=[mb.TensorSpec(shape=(b, 4), dtype=types.fp32)],
        opset_version=ct.target.iOS16,
    )
    def prog(x):
        two = mb.const(val=np.float32(2.0), name="two")
        one = mb.const(val=np.float32(1.0), name="one")
        return mb.add(x=mb.mul(x=x, y=two), y=one, name="y")

    mlm = ct.convert(
        prog,
        inputs=[ct.TensorType(name="x", shape=(ct.RangeDim(1, 8, default=1), 4), dtype=np.float32)],
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.iOS16,
    )
    mlm.short_description = "Dynamic Range batch [1..8, 4]: y = 2*x + 1"
    mlm.save(str(OUT / "dynamic_batch_range.mlpackage"))


def gen_dynamic_batch_enum() -> None:
    b = get_new_symbol()

    @mb.program(
        input_specs=[mb.TensorSpec(shape=(b, 4), dtype=types.fp32)],
        opset_version=ct.target.iOS16,
    )
    def prog(x):
        two = mb.const(val=np.float32(2.0), name="two")
        one = mb.const(val=np.float32(1.0), name="one")
        return mb.add(x=mb.mul(x=x, y=two), y=one, name="y")

    mlm = ct.convert(
        prog,
        inputs=[
            ct.TensorType(
                name="x",
                shape=ct.EnumeratedShapes(shapes=[(1, 4), (4, 4), (8, 4)], default=(1, 4)),
                dtype=np.float32,
            )
        ],
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.iOS16,
    )
    mlm.short_description = "Enumerated batch {[1,4], [4,4], [8,4]}: y = 2*x + 1"
    mlm.save(str(OUT / "dynamic_batch_enum.mlpackage"))


def gen_strided_odd() -> None:
    rng = np.random.default_rng(77)
    w = (rng.standard_normal((7, 1, 3, 3)) * 0.05).astype(np.float32)

    @mb.program(
        input_specs=[mb.TensorSpec(shape=(1, 7, 13, 17), dtype=types.fp32)],
        opset_version=ct.target.iOS16,
    )
    def prog(x):
        return mb.conv(x=x, weight=mb.const(val=w, name="w"), groups=7, pad_type="same", name="y")

    mlm = ct.convert(prog, convert_to="mlprogram", minimum_deployment_target=ct.target.iOS16)
    mlm.short_description = "Odd spatial shape [1,7,13,17] producing row-padded strides"
    mlm.save(str(OUT / "strided_odd.mlpackage"))


def gen_image_bgra() -> None:
    # Input image [1, 3, 16, 16] RGB/BGRA (CoreML accepts BGRA/ARGB CVPixelBuffer) -> Image output [1, 3, 16, 16]
    @mb.program(
        input_specs=[mb.TensorSpec(shape=(1, 3, 16, 16), dtype=types.fp32)],
        opset_version=ct.target.iOS16,
    )
    def prog(x):
        half = mb.const(val=np.float32(0.5), name="half")
        return mb.mul(x=x, y=half, name="y")

    mlm = ct.convert(
        prog,
        inputs=[ct.ImageType(name="x", shape=(1, 3, 16, 16), color_layout=ct.colorlayout.RGB)],
        outputs=[ct.ImageType(name="y", color_layout=ct.colorlayout.RGB)],
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.iOS16,
    )
    spec = mlm.get_spec()
    out_img = spec.description.output[0].type.imageType
    out_img.width = 16
    out_img.height = 16
    out_img.colorSpace = FeatureTypes_pb2.ImageFeatureType.RGB
    mlm = ct.models.MLModel(spec, weights_dir=mlm.weights_dir, skip_model_load=True)
    mlm.short_description = "16x16 RGB image in/out (scales pixels by 0.5)"
    mlm.save(str(OUT / "image_rgb.mlpackage"))


def gen_image_gray8() -> None:
    @mb.program(
        input_specs=[mb.TensorSpec(shape=(1, 1, 16, 16), dtype=types.fp32)],
        opset_version=ct.target.iOS16,
    )
    def prog(x):
        half = mb.const(val=np.float32(0.5), name="half")
        return mb.mul(x=x, y=half, name="y")

    mlm = ct.convert(
        prog,
        inputs=[ct.ImageType(name="x", shape=(1, 1, 16, 16), color_layout=ct.colorlayout.GRAYSCALE)],
        outputs=[ct.ImageType(name="y", color_layout=ct.colorlayout.GRAYSCALE)],
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.iOS16,
    )
    spec = mlm.get_spec()
    out_img = spec.description.output[0].type.imageType
    out_img.width = 16
    out_img.height = 16
    out_img.colorSpace = FeatureTypes_pb2.ImageFeatureType.GRAYSCALE
    mlm = ct.models.MLModel(spec, weights_dir=mlm.weights_dir, skip_model_load=True)
    mlm.short_description = "16x16 Gray8 image in/out (scales pixels by 0.5)"
    mlm.save(str(OUT / "image_gray8.mlpackage"))


def gen_dict_string_classifier() -> None:
    # neuralNetworkClassifier: x:[3] -> classLabel (String) + classProbability (Dictionary<String, Double>)
    m = Model_pb2.Model()
    m.specificationVersion = 4
    m.description.metadata.shortDescription = "Synthetic argmax classifier returning String + Dictionary<String, Double>"
    m.description.metadata.userDefined["author"] = "coreml-rs-tests"
    m.description.predictedFeatureName = "classLabel"
    m.description.predictedProbabilitiesName = "classProbability"

    fx = m.description.input.add()
    fx.name = "x"
    fx.type.multiArrayType.shape.extend([3, 1, 1])
    fx.type.multiArrayType.dataType = FeatureTypes_pb2.ArrayFeatureType.FLOAT32

    fl = m.description.output.add()
    fl.name = "classLabel"
    fl.type.stringType.SetInParent()

    fp = m.description.output.add()
    fp.name = "classProbability"
    fp.type.dictionaryType.stringKeyType.SetInParent()

    clf = m.neuralNetworkClassifier
    clf.arrayInputShapeMapping = 1
    clf.stringClassLabels.vector.extend(["neg", "zero", "pos"])
    layer = clf.layers.add()
    layer.name = "softmax"
    layer.input.append("x")
    layer.output.append("classProbability")
    layer.softmax.SetInParent()
    save_proto("classifier_dict_str", m)


def gen_dict_input_and_string_input() -> None:
    # 1. dictVectorizer: Dictionary<String, Double> -> [3] Double
    m = Model_pb2.Model()
    m.specificationVersion = 4
    m.description.metadata.shortDescription = "Dictionary<String, Double> -> Double[3]"
    fi = m.description.input.add()
    fi.name = "features"
    fi.type.dictionaryType.stringKeyType.SetInParent()
    fo = m.description.output.add()
    fo.name = "vec"
    fo.type.dictionaryType.int64KeyType.SetInParent()
    m.dictVectorizer.stringToIndex.vector.extend(["a", "b", "c"])
    save_proto("dict_in", m)

    # 2. oneHotEncoder: String -> Dictionary<Int64, Double>
    m2 = Model_pb2.Model()
    m2.specificationVersion = 4
    m2.description.metadata.shortDescription = "String -> Dictionary<Int64, Double> one-hot"
    fi2 = m2.description.input.add()
    fi2.name = "label"
    fi2.type.stringType.SetInParent()
    fo2 = m2.description.output.add()
    fo2.name = "onehot"
    fo2.type.dictionaryType.int64KeyType.SetInParent()
    m2.oneHotEncoder.stringCategories.vector.extend(["cat", "dog", "bird"])
    m2.oneHotEncoder.outputSparse = True
    save_proto("string_in_dict_i64", m2)

    # 3. Sequence<String> input via identity model
    m3 = Model_pb2.Model()
    m3.specificationVersion = 5
    m3.description.metadata.shortDescription = "Identity passthrough for Sequence<String>"
    for coll in (m3.description.input, m3.description.output):
        f = coll.add()
        f.name = "seq"
        f.type.sequenceType.stringType.SetInParent()
        f.type.sequenceType.sizeRange.lowerBound = 1
        f.type.sequenceType.sizeRange.upperBound = 8
    m3.identity.SetInParent()
    save_proto("sequence_string_id", m3)

    # 4. Sequence<Int64> input via identity model
    m4 = Model_pb2.Model()
    m4.specificationVersion = 5
    m4.description.metadata.shortDescription = "Identity passthrough for Sequence<Int64>"
    for coll in (m4.description.input, m4.description.output):
        f = coll.add()
        f.name = "seq"
        f.type.sequenceType.int64Type.SetInParent()
        f.type.sequenceType.sizeRange.lowerBound = 1
        f.type.sequenceType.sizeRange.upperBound = 8
    m4.identity.SetInParent()
    save_proto("sequence_i64_id", m4)


def gen_stateful_accum() -> None:
    @mb.program(
        input_specs=[
            mb.TensorSpec(shape=(4,), dtype=types.fp16),
            mb.StateTensorSpec(shape=(4,), dtype=types.fp16),
        ],
        opset_version=ct.target.iOS18,
    )
    def prog(x, acc):
        cur = mb.read_state(input=acc)
        nxt = mb.add(x=cur, y=x)
        mb.coreml_update_state(state=acc, value=nxt)
        return mb.identity(x=nxt, name="y")

    mlm = ct.convert(
        prog,
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.iOS18,
    )
    mlm.short_description = "Stateful accumulator (macOS 15+): acc += x; return acc"
    mlm.save(str(OUT / "stateful_accum.mlpackage"))


def gen_multifunction() -> None:
    tmp_dir = OUT / "_mf_tmp"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True)

    @mb.program(input_specs=[mb.TensorSpec(shape=(4,), dtype=types.fp32)], opset_version=ct.target.iOS18)
    def prog_double(x):
        return mb.mul(x=x, y=mb.const(val=np.float32(2.0), name="k"), name="y")

    @mb.program(input_specs=[mb.TensorSpec(shape=(4,), dtype=types.fp32)], opset_version=ct.target.iOS18)
    def prog_triple(x):
        return mb.mul(x=x, y=mb.const(val=np.float32(3.0), name="k"), name="y")

    p_double = tmp_dir / "double.mlpackage"
    p_triple = tmp_dir / "triple.mlpackage"
    ct.convert(prog_double, convert_to="mlprogram", minimum_deployment_target=ct.target.iOS18).save(str(p_double))
    ct.convert(prog_triple, convert_to="mlprogram", minimum_deployment_target=ct.target.iOS18).save(str(p_triple))

    desc = MultiFunctionDescriptor()
    desc.add_function(str(p_double), "main", "double")
    desc.add_function(str(p_triple), "main", "triple")
    desc.default_function_name = "double"
    save_multifunction(desc, str(OUT / "multifunction.mlpackage"))
    shutil.rmtree(tmp_dir)


def main() -> None:
    reset_out(OUT)
    generators = [
        ("affine_f64", gen_nn_affine_f64),
        ("affine_f32", gen_nn_affine_f32),
        ("affine_f16", gen_mlprog_affine_f16),
        ("add_i32", gen_mlprog_add_i32),
        ("add_i8", gen_mlprog_add_i8),
        ("mixed_io", gen_mlprog_mixed_io),
        ("dynamic_batch_range", gen_dynamic_batch_range),
        ("dynamic_batch_enum", gen_dynamic_batch_enum),
        ("strided_odd", gen_strided_odd),
        ("image_rgb", gen_image_bgra),
        ("image_gray8", gen_image_gray8),
        ("classifier_dict_str", gen_dict_string_classifier),
        ("dict_string_seq", gen_dict_input_and_string_input),
        ("stateful_accum", gen_stateful_accum),
        ("multifunction", gen_multifunction),
    ]
    for label, fn in generators:
        try:
            fn()
            print(f"OK   {label}")
        except Exception as e:
            print(f"FAIL {label}: {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()

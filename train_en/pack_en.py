"""Pack trained English weights into the AE,UE,OE,HE assignment of tts_ru.py."""

import ast
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
for p in (str(ROOT), str(ROOT / "train_ru")):
    if p not in sys.path:
        sys.path.insert(0, p)

from pack import encode  # noqa: E402

EN_SHAPES = ((210, 44), (40, 44), (41, 40), (141, 18))


def main():
    src_path = ROOT / "tts_ru.py"
    with np.load(HERE / "build" / "weights.npz") as saved:
        weights = [saved[k] for k in "AUOH"]
    weights = [w.astype(np.int8, copy=False) for w in weights]
    assignment = encode(weights, EN_SHAPES)
    assignment = assignment.replace("A,U,O,H = unpack(", "AE,UE,OE,HE = unpack(", 1)
    assert assignment.endswith(")")
    assignment = assignment[:-1] + ",\n ((210,44),(40,44),(41,40),(141,18)))"
    # verify decode
    import tts_ru

    node = ast.parse(assignment).body[0].value
    args = [ast.literal_eval(a) for a in node.args[:2]]
    decoded = tts_ru.unpack(args[0], args[1], EN_SHAPES)
    for got, exp in zip(decoded, weights, strict=True):
        np.testing.assert_array_equal(got, exp)

    source = src_path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    match = None
    for stmt in tree.body:
        if not isinstance(stmt, ast.Assign) or not isinstance(stmt.value, ast.Call):
            continue
        if getattr(stmt.value.func, "id", "") != "unpack":
            continue
        names = [e.id for e in getattr(stmt.targets[0], "elts", []) if isinstance(e, ast.Name)]
        if names == ["AE", "UE", "OE", "HE"]:
            match = stmt
            break
    if match is None:
        raise SystemExit("AE,UE,OE,HE unpack assignment not found in tts_ru.py")
    lines = source.splitlines(keepends=True)
    lines[match.lineno - 1 : match.end_lineno] = [assignment + "\n"]
    src_path.write_text("".join(lines), encoding="utf-8")
    print("updated English weights in", src_path, src_path.stat().st_size, "bytes")


if __name__ == "__main__":
    main()

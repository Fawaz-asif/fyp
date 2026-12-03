"""Check every example against shot_schema.json. Files starting with bad_ must FAIL, all others must PASS."""
import json, glob, os, sys
from jsonschema import Draft202012Validator

schema = json.load(open(os.path.join(os.path.dirname(__file__), "shot_schema.json")))
Draft202012Validator.check_schema(schema)          # is the schema itself valid?
v = Draft202012Validator(schema)

ok = True
for path in sorted(glob.glob(os.path.join(os.path.dirname(__file__), "examples", "*.json"))):
    name = os.path.basename(path)
    errors = list(v.iter_errors(json.load(open(path))))
    expect_fail = name.startswith("bad_")
    passed = (len(errors) > 0) == expect_fail
    ok &= passed
    status = "OK  " if passed else "FAIL"
    if errors:
        def leaves(errs):                                  # dig into oneOf/anyOf sub-errors
            for x in errs:
                yield from (leaves(x.context) if x.context else [x])
        e = max(leaves(errors), key=lambda x: len(x.absolute_path))   # deepest error = most specific reason
        where = "/".join(str(p) for p in e.absolute_path) or "top"
        detail = f"rejected at {where}: {e.message[:80]}"
    else:
        detail = "valid"
    print(f"{status} {name:38s} {detail}")
sys.exit(0 if ok else 1)

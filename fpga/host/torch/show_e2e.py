import json
r = json.load(open("/tmp/e2e.json"))
r["runs"] = {l: {k: v for k, v in rr.items() if k != "steps"} for l, rr in r["runs"].items()}
print(json.dumps(r))

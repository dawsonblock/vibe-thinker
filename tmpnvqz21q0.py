
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Mock the orchestrator BEFORE rfsn_cli imports it.
class FakeResult:
    answer = "4"
    verified = True

class FakeOrchestrator:
    def __init__(self, **kwargs):
        pass
    async def run(self, question):
        # Print the question to stderr so the test can verify it.
        print(f"QUESTION:{question}", file=sys.stderr)
        return FakeResult()

# Patch the module before rfsn_cli imports it.
# The real implementation now lives under vibe_thinker/, so we mock both
# the package submodule and the root wrapper alias.
import types
fake_mod = types.ModuleType("vibe_thinker.hybrid_orchestrator")
fake_mod.HybridReasoningOrchestrator = FakeOrchestrator
sys.modules["vibe_thinker.hybrid_orchestrator"] = fake_mod
sys.modules["hybrid_orchestrator"] = fake_mod

# Also mock the other heavy imports.
for mod_name in ["rfsn_job_queue", "federated_queue"]:
    for full_name in [f"vibe_thinker.{mod_name}", mod_name]:
        if full_name not in sys.modules:
            fake = types.ModuleType(full_name)
            fake.make_job_queue = lambda *a, **kw: None
            fake.JobQueue = type("JobQueue", (), {})
            sys.modules[full_name] = fake

import rfsn_cli
sys.argv = ["rfsn_cli.py", "run", "What is 2+2?"]
try:
    rc = rfsn_cli.main()
except SystemExit as e:
    rc = e.code
    import os
    os._exit(rc if isinstance(rc, int) else 0)
import os
os._exit(rc if isinstance(rc, int) else 0)

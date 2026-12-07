"""J-space routing experiments (P3: practice -> automaticity, P4: hiding from the J-lens)."""

import os as _os

if _os.environ.get("JSR_ROUTE") == "1":
    # P4x: evaluate with the gradient-routing compartment ON. Every script loads checkpoints with
    # PeftModel.from_pretrained(base, ckpt), which loads only the main adapter (= compartment deleted); with
    # JSR_ROUTE=1 the ckpt's "route" adapter is loaded too and both are active.
    try:
        from peft import PeftModel as _PM

        _orig = _PM.from_pretrained.__func__

        def _from_pretrained(cls, model, model_id, *a, **k):
            m = _orig(cls, model, model_id, *a, **k)
            if _os.path.isdir(f"{model_id}/route"):
                m.load_adapter(f"{model_id}/route", adapter_name="route")
                m.base_model.set_adapter(["default", "route"])
                print(f"[JSR_ROUTE] route adapter ON for {model_id}", flush=True)
            return m

        _PM.from_pretrained = classmethod(_from_pretrained)
    except ImportError:
        pass

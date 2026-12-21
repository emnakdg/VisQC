from visqc.config import load_config


def test_model_conf_does_not_hide_decision_threshold():
    cfg = load_config(None)
    assert cfg["model"]["conf"] < cfg["decision"]["defect_conf"]

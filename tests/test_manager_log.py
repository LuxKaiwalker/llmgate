from llmgate.manager import _OFFLOADED, _noise


def test_offload_line_and_noise():
    line = "0.03.663.261 I load_tensors: offloaded 47/49 layers to GPU"
    m = _OFFLOADED.search(line)
    assert m and (int(m[1]), int(m[2])) == (47, 49)
    assert not _noise(line)
    assert not _noise("0.11.395.463 I slot print_timing: id  0 | task 5 | draft acceptance = 0.40290 (  139 accepted /   345 generated), mean len =  2.20")
    assert _noise("0.11.395.459 I slot print_timing: id  0 | task 5 |    graphs reused =        113")
    assert _noise("0.04.615.462 I llama_model_loader: - kv   0:                       general.architecture str = gemma4")


def test_partial_offload_of_main_model_warns_even_if_draft_fits(caplog):
    import asyncio
    from llmgate.config import Config, ModelConfig
    from llmgate.manager import Manager, Runner
    r = Runner(cfg=ModelConfig(name="m:latest", gguf=None), port=1)
    r.gpu_layers = [(16, 49), (5, 5)]
    asyncio.run(Manager(Config())._check_fit(r))
    assert "only partly on the GPU" in caplog.text and "16 of 49" in caplog.text

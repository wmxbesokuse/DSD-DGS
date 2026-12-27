"""Check dimensions, axis gates, FFT scaling and concatenation on CPU, without EEG files."""
import torch
from mymodel import TimeFreqNet


@torch.no_grad()
def check(c, k, t, step, low, bins):
    torch.manual_seed(3407)
    model = TimeFreqNet(num_channels=c, num_classes=k, T=t, freq_low=low,
                        freq_high=64., freq_res=step).eval()
    f, h = model.freq_branch, model.time_branch
    d, p, q = 4*c, t//4, t//32
    shapes, values = {}, {}

    def watch(name, module):
        def save(_, args, out):
            shapes[name] = tuple(out.shape[1:])
            values[name] = out
            if name == "logits":
                values["fusion"] = args[0]
        module.register_forward_hook(save)

    for name, module in [
        ("spectrum", f.transform), ("expansion", f.spatial_filter),
        ("mix", f.band_fuse), ("refine_1", f.freq_refine.blocks[0]),
        ("refine_2", f.freq_refine.blocks[1]), ("freq_gate", f.gate),
        ("freq_channel", f.gate.channel_gate), ("freq_axis", f.gate.temporal_gate),
        ("multi", h.ms_mix), ("space", h.depthwise_conv), ("pool1", h.pool1),
        ("residual_path", h.bn2), ("pool2", h.pool2), ("time_gate", h.gate),
        ("time_channel", h.gate.channel_gate), ("time_axis", h.gate.temporal_gate),
        ("time", h), ("frequency", f), ("hidden", model.classifier[1]),
        ("logits", model.classifier)]:
        watch(name, module)
    x = torch.randn(2, c, t)
    y = model(x)
    assert torch.isfinite(y).all()
    expected = {"spectrum": (2*c, bins), "freq_channel": (d,1,1),
                "freq_axis": (1,1,bins), "multi": (64,c,t), "space": (64,1,t),
                "pool1": (64,1,p), "residual_path": (64,1,p), "pool2": (64,1,q),
                "time_gate": (64,1,q), "time_channel": (64,1,1), "time_axis": (1,1,q),
                "time": (64*q,), "frequency": (d*bins,), "hidden": (6*k,), "logits": (k,)}
    for key in ["expansion", "mix", "refine_1", "refine_2", "freq_gate"]:
        expected[key] = (d,1,bins)
    assert shapes == expected, (shapes, expected)
    assert [conv.kernel_size[1] for conv in h.ms_convs] == [64,128,min(256,t)]
    assert [conv.out_channels for conv in h.ms_convs] == [21,21,22]
    assert f.freq_refine.kernel_sizes == [15,15]
    n = round(256/step)
    spec = torch.fft.rfft(x, n=n)[...,round(low/step):round(64/step)]
    torch.testing.assert_close(values["spectrum"], torch.cat([spec.real, spec.imag], 1)/t)
    torch.testing.assert_close(values["fusion"], torch.cat([values["time"], values["frequency"]], 1))
    assert model.classifier[1].in_features == d*bins + 64*q
    print(f"C={c}, K={k}, T={t}, FFT={n}, L={bins}, Q={q}, "
          f"MLP={d*bins+64*q}->{6*k}->{k}, parameters={sum(z.numel() for z in model.parameters())}")


if __name__ == "__main__":
    torch.set_num_threads(1)
    for length in [128,192,256,320,384]:
        check(8,12,length,0.25,8.,224)
    check(9,20,256,0.2,5.,295)

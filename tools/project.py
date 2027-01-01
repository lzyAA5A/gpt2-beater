"""从 train.log 的 eval 曲线外推最终 val loss。

模型：L(T) = L_inf + A * T^(-alpha)   （T = 已见 token 数）
对若干固定的 L_inf 做最小二乘拟合（ln 空间），输出：
  - 拟合出的 alpha / A
  - 在目标 token 预算处的预测 loss
  - 达到 val_loss 3.33（赢 GPT-2 的线）还差多少

用法: python tools/project.py [--budget-tokens 2.097e9] [--target 3.33]
"""
import argparse
import math
import re

LOG = r"F:\1231\gpt2-beater\data\train.log"
TOK_PER_ITER = 1024 * 4 * 8  # seq * micro * accum


def load_curve():
    pts = []
    pat = re.compile(r"eval iter (\d+) val_loss ([\d.]+)")
    with open(LOG, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            m = pat.search(line)
            if m:
                pts.append((int(m.group(1)) * TOK_PER_ITER / 1e6, float(m.group(2))))
    return pts


def fit(pts, linf):
    """least squares for ln(L - linf) = a + b*ln(T); returns alpha, A, rms"""
    xs, ys = [], []
    for t, l in pts:
        r = l - linf
        if r <= 1e-6:
            return None
        xs.append(math.log(t))
        ys.append(math.log(r))
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    b = sxy / sxx
    a = my - b * mx
    alpha, A = -b, math.exp(a)
    # rms in loss space
    err = [abs((linf + A * t ** (-alpha)) - l) for t, l in pts]
    return alpha, A, math.sqrt(sum(e * e for e in err) / n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget-tokens", type=float, default=2.097e9)
    ap.add_argument("--target", type=float, default=3.33)
    ap.add_argument("--linf", type=float, nargs="*", default=[2.9, 3.0, 3.1, 3.2, 3.3])
    args = ap.parse_args()

    pts = load_curve()
    if len(pts) < 4:
        print(f"only {len(pts)} eval points, need >=4 to extrapolate")
        return
    print(f"{len(pts)} eval points, last: {pts[-1][0]:.0f}M tok val {pts[-1][1]:.4f}")
    print(f"budget {args.budget_tokens/1e9:.3f}B tok, target loss < {args.target}")
    print(f"{'L_inf':>7} {'alpha':>7} {'A':>8} {'rms':>7} {'pred@budget':>12} "
          f"{'needs':>8} {'tokens_to_target':>18}")
    for linf in args.linf:
        r = fit(pts, linf)
        if r is None:
            continue
        alpha, A, rms = r
        tb = args.budget_tokens / 1e6  # fit uses T in millions of tokens
        pred = linf + A * tb ** (-alpha)
        # tokens needed to reach target:  L_inf + A*T^-alpha = target
        need = ""
        if linf < args.target:
            t_need = (A / (args.target - linf)) ** (1.0 / alpha)
            need = f"{t_need/1e3:.2f}B"
        print(f"{linf:>7.2f} {alpha:>7.3f} {A:>8.4f} {rms:>7.4f} {pred:>12.4f} "
              f"{pred - args.target:>+8.4f} {need:>18}")


if __name__ == "__main__":
    main()

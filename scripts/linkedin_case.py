"""Render the LinkedIn Engineering case study separately from local results."""
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import qrcode

ARTICLE = ("https://www.linkedin.com/blog/engineering/ai/"
           "how-we-leveraged-vllm-to-power-our-genai-applications")
NAVY, TEAL, BLUE, SLATE = "#142F46", "#00766D", "#235FA5", "#49647B"


def draw():
    fig = plt.figure(figsize=(16, 9), dpi=120, facecolor="white")

    def text(x, y, label, size, color=NAVY, bold=False, **kwargs):
        return fig.text(x, y, label, fontsize=size, color=color,
                        family="DejaVu Sans", weight="bold" if bold else "normal",
                        **kwargs)

    def rule(y):
        fig.add_artist(Line2D([.055, .945], [y, y], transform=fig.transFigure,
                              lw=1.1, color="#D6E2EA"))

    text(.055, .921, "INDUSTRY CASE STUDY     /     LINKEDIN", 14, TEAL, True)
    text(.053, .812, "How LinkedIn uses vLLM in production", 33, bold=True)
    rule(.758)
    for x, number, unit in [
        (.055, "50+", "GenAI use cases"),
        (.327, "Thousands", "of production hosts"),
        (.688, "60+", "GPUs saved on one workload"),
    ]:
        text(x, .625, number, 42, BLUE, True)
        text(x, .565, unit, 16, NAVY, True)
    text(.055, .481, "LinkedIn reported roughly 10% higher throughput at saturation on that workload.", 17, SLATE)
    rule(.424)

    text(.055, .35, "Hiring Assistant", 19, TEAL, True)
    text(.055, .295, "Over half of requests shared a prefix.", 16)
    text(.055, .247, "Prefix caching let vLLM reuse work when", 16)
    text(.055, .199, "evaluating candidates for the same role.", 16)
    text(.535, .35, "AI Job Search", 19, TEAL, True)
    text(.535, .295, "Batching and streaming helped process", 16)
    text(.535, .247, "search queries at scale. The P95 latency", 16)
    text(.535, .199, "target was under 600 ms.", 16)
    text(.055, .107, "Collaborators", 13, NAVY, True)
    text(.185, .107, "Red Hat, UC Berkeley Sky Computing, NVIDIA and LMCache", 13, SLATE)
    text(.055, .046, "LinkedIn Engineering  ·  26 Aug 2025  ↗", 12, BLUE, url=ARTICLE)

    qr = qrcode.QRCode(error_correction=qrcode.constants.ERROR_CORRECT_M, border=4)
    qr.add_data(ARTICLE)
    qr.make(fit=True)
    bitmap = qr.get_matrix()
    side = len(bitmap) * 4
    ax = fig.add_axes([(1840-side)/1920, 10/1080, side/1920, side/1080])
    ax.set_xlim(0, len(bitmap))
    ax.set_ylim(len(bitmap), 0)
    for y, row in enumerate(bitmap):
        for x, dark in enumerate(row):
            if dark:
                ax.add_patch(Rectangle((x, y), 1, 1, linewidth=0, facecolor="black",
                                       antialiased=False))
    ax.set_axis_off()
    return fig

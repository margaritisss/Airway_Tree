"""Build the README figures in docs/images/ from the figures of the report.

Run from anywhere:  python docs/make_readme_figures.py
"""

from pathlib import Path                                  # path handling

import matplotlib                                         # plotting library, configured below
matplotlib.use("Agg")                                     # render straight to files, no display needed
import matplotlib.pyplot as plt                           # figure layout
from matplotlib.lines import Line2D                       # dots for the cluster legend
from PIL import Image                                     # image loading and cropping

ROOT = Path(__file__).resolve().parent.parent             # repository root (this file is in docs/)
FIGURES = ROOT / "report" / "figures"                     # figures used in the report
OUT = ROOT / "docs" / "images"                            # images shown in the README

DARK = "#0d1117"                                          # dark panel, keeps grey renders readable in both themes
LIGHT_TEXT = "#e6edf3"                                    # text colour on the dark panel
DARK_TEXT = "#1f2328"                                     # text colour on a white panel
CLUSTER_COLOURS = ["#2684f6", "#ab380b", "#11db94"]       # marker colours of clusters 0, 1, 2 in the UMAP plots
UMAP_PLOT_WIDTH = 2540                                    # pixels kept from each UMAP image (drops its small legend)
SAVE_DPI = 75                                             # 100 px per inch in the layout, saved at 75 % size


def load(name):
    """Open a report figure, keeping its transparency."""
    return Image.open(FIGURES / name).convert("RGBA")     # RGBA so transparent pixels show the panel colour


def save(fig, name):
    """Write a figure into docs/images and free it."""
    fig.savefig(OUT / name, dpi=SAVE_DPI, facecolor=fig.get_facecolor())  # keep the panel colour in the file
    plt.close(fig)                                        # release memory before the next figure


def show_image(ax, image, panel):
    """Draw an image on an axis with no ticks or frame."""
    ax.imshow(image)                                      # the render itself
    ax.set_facecolor(panel)                               # colour behind transparent pixels
    ax.axis("off")                                        # hide ticks and frame


def shrink(image, scale):
    """Resize an image by a factor, keeping its proportions."""
    if scale == 1:                                        # nothing to do at full size
        return image
    size = (round(image.size[0] * scale), round(image.size[1] * scale))  # new (width, height)
    return image.resize(size, Image.LANCZOS)              # LANCZOS = sharp downsampling filter


def labelled_render(source, labels, positions, name, notes=()):
    """Put a render holding two trees on a dark panel, with a label under each tree."""
    image = load(source)                                  # one image with two trees side by side
    width, height = image.size                            # size of the render in pixels
    label_band = 90                                       # pixels reserved under the render for labels
    total = height + label_band                           # full figure height in pixels
    fig = plt.figure(figsize=(width / 100, total / 100), facecolor=DARK)  # 100 px per inch
    ax = fig.add_axes([0, label_band / total, 1, height / total])  # render fills the top part
    show_image(ax, image, DARK)                           # draw it on the dark panel
    for x, text in zip(positions, labels):                # one label under the centre of each tree
        fig.text(x, 0.025, text, color=LIGHT_TEXT, ha="center", fontsize=26)  # (ha = horizontal alignment)
    for x, y, text in notes:                              # small notes placed in image pixels
        ax.text(x, y, text, color=LIGHT_TEXT, va="center", fontsize=22)  # (va = vertical alignment)
    save(fig, name)                                       # write the PNG


def two_panels(images, titles, panel, text_colour, name, legend=None, fontsize=30):
    """Show two images next to each other, each with a title, plus an optional legend."""
    width = sum(image.size[0] for image in images)        # images are placed edge to edge
    height = max(image.size[1] for image in images)       # tallest image sets the row height
    title_band = round(5.5 * fontsize)                    # pixels above the images for two-line titles
    legend_band = round(3.5 * fontsize) if legend else 30 # pixels below the images
    total = height + title_band + legend_band             # full figure height in pixels
    fig = plt.figure(figsize=(width / 100, total / 100), facecolor=panel)  # 100 px per inch
    left = 0.0                                            # running x position of the next panel
    for image, title in zip(images, titles):              # one panel per image
        share = image.size[0] / width                     # fraction of the figure width it takes
        rect = [left, legend_band / total, share, height / total]  # (left, bottom, width, height)
        ax = fig.add_axes(rect)                           # axis sized to the image
        show_image(ax, image, panel)                      # draw the image
        ax.set_title(title, color=text_colour, fontsize=fontsize, pad=fontsize * 0.8)  # title above
        left += share                                     # next panel starts where this one ends
    if legend:                                            # only the UMAP figure has a legend
        fig.legend(handles=legend, loc="lower center", ncol=len(legend), frameon=False,
                   fontsize=fontsize * 0.9, labelcolor=text_colour)  # one row of entries at the bottom
    save(fig, name)                                       # write the PNG


def cluster_legend():
    """Legend entries for the three K-means clusters."""
    entries = []                                          # one dot per cluster
    for index, colour in enumerate(CLUSTER_COLOURS):      # cluster number and its colour
        dot = Line2D([], [], marker="o", linestyle="", markersize=18, color=colour,
                     label=f"Cluster {index}")            # a dot with no line (linestyle "")
        entries.append(dot)                               # keep it for the legend
    return entries                                        # used by two_panels


def umap_plot(name):
    """Load a UMAP scatter plot without its built-in legend, at half size."""
    image = load(f"clustering/{name}")                    # one Plotly export from the report
    plot = image.crop((0, 0, UMAP_PLOT_WIDTH, image.size[1]))  # plot area only (left, top, right, bottom)
    return shrink(plot, 0.5)                              # half size, so the titles stay readable


def main():
    """Build every README figure."""
    OUT.mkdir(parents=True, exist_ok=True)                # create docs/images if needed

    labels = ["Ground truth", "DeepSDF reconstruction"]   # the two trees in each reconstruction render
    labelled_render("AIIB23.png", labels, [0.25, 0.75], "hero_aiib23.png")  # banner of the README
    labelled_render("ATM22.png", labels, [0.26, 0.74], "reconstruction_atm22.png")  # second dataset

    without_normal = shrink(load("recon_without_normal_.png"), 0.75)  # loss on SDF values only
    with_normal = shrink(load("recon_with_normal_.png"), 0.75)  # loss with the normal term
    ablation_titles = ["SDF values only", "With the normal term"]  # what changes between the panels
    two_panels([without_normal, with_normal], ablation_titles, DARK, LIGHT_TEXT,
               "normal_term_ablation.png")                # same tree, trained with the two losses

    umaps = [umap_plot("unreg_kmeans_umap_2d.png"), umap_plot("reg_kmeans_umap_2d.png")]  # the main result
    umap_titles = [
        "Without registration\nclusters of 140, 107 and 172 trees",
        "With affine registration\nclusters of 151, 200 and 68 trees",
    ]                                                     # condition and K-means cluster sizes
    two_panels(umaps, umap_titles, "white", DARK_TEXT, "umap_unregistered_vs_registered.png",
               legend=cluster_legend(), fontsize=34)      # white panel matches the Plotly background

    levels = ["Segment level", "Lobe level"]              # the two panels of the ectasia render
    colour_bar = [(935, 75, "low"), (935, 800, "high")]   # ends of the ectasia colour bar, in image pixels
    labelled_render("morph_signatures_ours.png", levels, [0.22, 0.78], "ectasia_segment_vs_lobe.png",
                    notes=colour_bar)                     # same tree, descriptor at two levels


if __name__ == "__main__":
    main()                                                # run only when executed as a script

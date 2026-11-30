"""Contact sheet of every deck figure, in slide order then backups: results/deck/overview.png.

    $EDGE_PY eval/deck_overview.py
"""
from PIL import Image, ImageDraw, ImageFont

import deck_style as ds

FILES = ["s02_reach_vs_reliability", "s03_the_paper", "s04_why_the_edge_matters", "s05_grading_bug",
         "s06_grading_not_learning", "s07_edge_above_band", "s08_what_we_built", "s09_staircase",
         "s10_every_climber_doubles", "s11_steps_vs_reach", "s12_depth_costs_reliability", "s13_where_levels_learn",
         "s14_range_vs_climb", "s15_success_by_level",
         "timeline_table_B", "backup_every_arm", "backup_left_early", "backup_bandit_q",
         "backup_informative_over_training"]


def main(width: int = 1000, cols: int = 3) -> None:
    cell_h = round(width * 7.5 / 13.33)           # a 16:9 cell; each figure is scaled to fit inside it
    ims = [Image.open(ds.OUT / f"{f}.png").convert("RGB") for f in FILES]
    ims = [i.resize((round(i.width * k), round(i.height * k)))
           for i in ims for k in [min(width / i.width, cell_h / i.height)]]
    h = cell_h + 40
    rows = (len(ims) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * width + (cols - 1) * 16, rows * h), "white")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.truetype("DejaVuSans-Bold.ttf", 26)
    for k, (im, f) in enumerate(zip(ims, FILES)):
        x, y = (k % cols) * (width + 16), (k // cols) * h
        draw.text((x + 8, y + 4), f, fill=ds.INK2, font=font)
        sheet.paste(im, (x, y + 36))
    sheet.save(ds.OUT / "overview.png")
    print(ds.OUT / "overview.png", sheet.size, f"{len(FILES)} figures")


if __name__ == "__main__":
    main()

"""Development only: draws the real HUD code into PNG files. Needs lupa, Pillow and any CJK font.

    python preview_hud.py FONT OUT_DIR

The table behind the panel is a plain stand-in. No game code or art is used.
"""
import json
from pathlib import Path
import sys

from PIL import Image, ImageDraw, ImageFont
from lupa.luajit21 import LuaRuntime

HERE = Path(__file__).resolve().parent
SS = 2  # Supersampling


class Font:
    def __init__(self, path, px):
        self.px, self.f, self.big = px, ImageFont.truetype(path, px), ImageFont.truetype(path, px * SS)

    def getWidth(self, *text):  # lupa passes the object itself only for some call forms
        return self.f.getlength(str(text[-1]))

    def getHeight(self, *_):
        return int(self.px * 1.45)

    def hasGlyphs(self, *_):
        return True


class Canvas:
    """The part of love.graphics that the HUD uses."""
    def __init__(self, w, h, path):
        self.w, self.h, self.path = w, h, path
        self.img = Image.new("RGBA", (w * SS, h * SS), (28, 62, 54, 255))
        self.color, self.width, self.font, self.clip = (255,) * 4, 1, Font(path, 14), None
        d = ImageDraw.Draw(self.img)
        for y in range(0, h * SS, 6):
            k = y / (h * SS)
            d.rectangle((0, y, w * SS, y + 6), fill=(int(30 + 14 * k), int(66 + 16 * k), int(58 + 10 * k), 255))

    def setColor(self, r, g=None, b=None, a=None):
        c = [r[i] for i in range(1, len(r) + 1)] if g is None else [r, g, b, 1 if a is None else a]
        c += [1] * (4 - len(c))
        self.color = tuple(int(255 * max(0, min(1, x))) for x in c)

    def paint(self, box, draw):
        x0, y0 = max(0, int(box[0] * SS) - 4), max(0, int(box[1] * SS) - 4)
        x1, y1 = min(self.w * SS, int(box[2] * SS) + 5), min(self.h * SS, int(box[3] * SS) + 5)
        if x1 <= x0 or y1 <= y0:
            return
        layer = Image.new("RGBA", (x1 - x0, y1 - y0), self.color[:3] + (0,))
        draw(ImageDraw.Draw(layer), x0, y0)
        if self.clip:
            cx, cy, cw, ch = (v * SS for v in self.clip)
            keep = Image.new("L", layer.size, 0)
            ImageDraw.Draw(keep).rectangle((cx - x0, cy - y0, cx + cw - x0, cy + ch - y0), fill=255)
            layer = Image.composite(layer, Image.new("RGBA", layer.size, self.color[:3] + (0,)), keep)
        self.img.alpha_composite(layer, (x0, y0))

    def rectangle(self, mode, x, y, w, h, rx=0, ry=None):
        if w <= 0 or h <= 0:
            return
        r = max(0, min(rx or 0, w / 2, h / 2)) * SS
        lw = max(1, round(self.width * SS))
        kw = dict(fill=self.color) if mode == "fill" else dict(outline=self.color, width=lw)
        self.paint((x, y, x + w, y + h), lambda d, a, b: d.rounded_rectangle(
            (x * SS - a, y * SS - b, (x + w) * SS - a, (y + h) * SS - b), r, **kw))

    def circle(self, mode, x, y, r):
        kw = dict(fill=self.color) if mode == "fill" else dict(outline=self.color, width=max(1, round(self.width * SS)))
        self.paint((x - r, y - r, x + r, y + r), lambda d, a, b: d.ellipse(
            ((x - r) * SS - a, (y - r) * SS - b, (x + r) * SS - a, (y + r) * SS - b), **kw))

    def polygon(self, mode, *p):
        if len(p) == 1:
            p = [p[0][i] for i in range(1, len(p[0]) + 1)]
        xs, ys = p[::2], p[1::2]
        self.paint((min(xs), min(ys), max(xs), max(ys)), lambda d, a, b: d.polygon(
            [(x * SS - a, y * SS - b) for x, y in zip(xs, ys)],
            **(dict(fill=self.color) if mode == "fill" else dict(outline=self.color, width=max(1, round(self.width * SS))))))

    def line(self, *p):
        xs, ys, m = p[::2], p[1::2], self.width
        self.paint((min(xs) - m, min(ys) - m, max(xs) + m, max(ys) + m), lambda d, a, b: d.line(
            [(x * SS - a, y * SS - b) for x, y in zip(xs, ys)], fill=self.color, width=max(1, round(m * SS)), joint="curve"))

    def print(self, text, x, y):
        f = self.font
        self.paint((x - 2, y - 2, x + f.f.getlength(str(text)) + 4, y + f.px * 1.7),
                   lambda d, a, b: d.text((x * SS - a, y * SS - b), str(text), font=f.big, fill=self.color))

    def table(self):
        fonts = {}
        def new_font(a, b=None):
            px = int(b if b is not None else a)
            return fonts.setdefault(px, Font(self.path, px))
        def scissor(*a):
            self.clip = a or None
        return dict(origin=lambda *a: None, setShader=lambda *a: None, push=lambda *a: None, pop=lambda *a: None,
                    getDimensions=lambda *a: (self.w, self.h), newFont=new_font, getFont=lambda *a: self.font,
                    setFont=lambda f: setattr(self, "font", f), setColor=self.setColor, setScissor=scissor,
                    setLineWidth=lambda x: setattr(self, "width", x), setLineStyle=lambda *a: None,
                    rectangle=self.rectangle, circle=self.circle, line=self.line, polygon=self.polygon, print=self.print)

    def save(self, path):
        self.img.resize((self.w, self.h), Image.LANCZOS).convert("RGB").save(path)


def cards(c, view):
    """Blank cards so that markers have something to point at."""
    for x, y, w, h, text, tint in view:
        c.setColor(0, 0, 0, .3)
        c.rectangle("fill", x + 3, y + 5, w, h, 8)
        c.setColor(*tint)
        c.rectangle("fill", x, y, w, h, 8)
        c.font = Font(c.path, max(12, int(w * .2)))
        c.setColor(.1, .12, .18)
        c.print(text, x + w * .1, y + h * .06)


def render(font, size, scene, out):
    w, h = size
    c = Canvas(w, h, font)
    lua = LuaRuntime(encoding="utf-8", unpack_returned_tuples=True)
    g = lua.globals()
    g.love = lua.table_from(dict(graphics=lua.table_from(c.table()), filesystem=lua.table()))
    g.print = lambda *a: None
    src = "\n".join((HERE / "RoadAdvisor" / n).read_text(encoding="utf-8") for n in ("public.lua", "main.lua"))
    lua.execute((HERE / "preview_scene.lua").read_text(encoding="utf-8"))
    lua.execute("__ROAD_ADVISOR_TEST_HOOK = function(ra) RA = ra end")
    lua.execute(src)
    shapes = json.loads(g.setup(scene, w, h))
    cards(c, [(*s[:5], tuple(s[5])) for s in shapes])
    g.paint()
    c.save(out)


if __name__ == "__main__":
    font, folder = sys.argv[1], Path(sys.argv[2])
    folder.mkdir(parents=True, exist_ok=True)
    jobs = [("play", (1920, 1080)), ("shop", (1920, 1080)), ("auto", (1920, 1080)), ("stopped", (1280, 720)),
            ("pack", (1280, 720)), ("wait", (2560, 1080)), ("folded", (1280, 720)), ("outside", (2560, 1440))]
    for scene, size in jobs:
        if len(sys.argv) < 4 or scene in sys.argv[3:]:
            render(font, size, scene, folder / f"{scene}-{size[0]}x{size[1]}.png")

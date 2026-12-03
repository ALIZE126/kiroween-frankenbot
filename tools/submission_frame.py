"""Video export of recorded runtime data, not a browser screen recording."""
import io
from functools import lru_cache

from PIL import Image, ImageDraw, ImageFont

SIZE = (1920, 1080)
BG, PANEL, LINE = '#0c1014', '#13191f', '#28323b'
INK, MUTED, MINT, AMBER, RED = '#e8eef2', '#91a3af', '#8ce1be', '#edc38a', '#f39b9b'


@lru_cache
def font(size, bold=False):
    try:
        return ImageFont.truetype('/System/Library/Fonts/HelveticaNeue.ttc', size, index=1 if bold else 0)
    except OSError:
        return ImageFont.truetype('DejaVuSans.ttf', size)


def text(d, xy, value, size=22, color=INK, width=600, lines=3, bold=False):
    f = font(size, bold)
    x, y = xy
    rows, line = [], ''
    for word in str(value or '').split():
        candidate = (line + ' ' + word).strip()
        if d.textlength(candidate, font=f) > width and line:
            rows.append(line)
            line = word
        else:
            line = candidate
    if line:
        rows.append(line)
    for row in rows[:lines]:
        d.text((x, y), row, font=f, fill=color)
        y += size + 7
    return y


def picture(image, png, box):
    x, y, w, h = box
    src = Image.open(io.BytesIO(png)).convert('RGB')
    src.thumbnail((w, h), Image.Resampling.LANCZOS)
    image.paste(src, (x + (w-src.width)//2, y + (h-src.height)//2))


def compose(snapshot, scene_png, input_png=None, caption=None):
    im = Image.new('RGB', SIZE, BG)
    d = ImageDraw.Draw(im)
    a, p = snapshot.get('agent', {}), snapshot.get('presentation', {})
    r, physical = snapshot.get('runtime', {}), snapshot.get('physical', {})
    ex = snapshot.get('model_exchange') or {}
    text(d, (26, 20), 'FRANKENBOT', 34, MINT, bold=True)
    text(d, (330, 30), 'Frankenstein / Kiroween 2026', 22, MUTED)
    text(d, (1210, 25), 'LIVE VLM  /  '+str(r.get('service', {}).get('model', '')), 20, MINT, width=680)
    text(d, (26, 90), 'Collect green. Leave red and blue.', 30, bold=True, width=1000)
    text(d, (26, 133), 'CONSTRAINT / Do not push crates with a fragile marking.', 22, AMBER, width=1200)
    text(d, (1370, 104), 'RECORDED RUNTIME / 1x SIM', 19, MUTED, width=520)
    d.rounded_rectangle((24, 184, 1272, 910), 12, fill=PANEL, outline=LINE)
    text(d, (42, 197), '01 / MUJOCO ENVIRONMENT', 19, MUTED)
    text(d, (950, 197), 'SIM %.1f s' % float(a.get('sim_time', 0)), 19, MINT, width=300)
    picture(im, scene_png, (24, 224, 1248, 686))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((42, 846, 1252, 896), 7, fill=BG, outline=LINE)
    action = 'Mission physically verified' if physical.get('goal_met') else (p.get('scene') or {}).get('title') or 'Ready'
    text(d, (58, 856), action, 23, MINT, width=1170, lines=1)
    d.rounded_rectangle((1296, 184, 1896, 910), 12, fill=PANEL, outline=LINE)
    text(d, (1316, 197), '02 / ACTUAL VLM EVIDENCE', 19, MUTED)
    if input_png:
        picture(im, input_png, (1312, 235, 568, 300))
    else:
        text(d, (1380, 345), 'Camera input appears when\nthe request is sent.', 24, MUTED, width=420)
    owner = snapshot.get('input_request') or {}
    frames = a.get('vision', {}).get('frames', [])
    fid = frames[-1]['frame_id'] if frames else 'No input yet'
    text(d, (1316, 545), fid + (' / Request #'+str(owner['request_id']) if owner else ''), 18, MUTED, width=560, lines=1)
    decision = p.get('decision') or {}
    pending = a.get('pending_llm') or []
    title = 'Waiting for live VLM response' if pending else decision.get('title', 'Ready for the first decision')
    text(d, (1316, 594), title, 25, INK, width=550, lines=3, bold=True)
    assessment = p.get('assessment') or {}
    y = 706
    for row in assessment.get('rows', []):
        value = row.get('value')
        label = 'FRAGILE' if value == 'present' else 'NO MARKING' if value == 'absent' else 'UNKNOWN'
        text(d, (1316, y), row['object_id']+' / '+label, 23,
             RED if value == 'present' else MINT, width=550, lines=1)
        y += 32
    recovery = snapshot.get('recovery_decision')
    if recovery:
        text(d, (1316, 785), 'RECOVERY #'+str(recovery['request_id'])+' / '+recovery['title'], 20, MINT, width=550, lines=2)
    stats = a.get('stats') or {}
    latency = ('%.1f s' % ex['latency_s']) if ex.get('latency_s') is not None else '--'
    text(d, (1316, 869), 'Requests %s   /   Last latency %s' % (stats.get('llm_calls', 0), latency), 20, MUTED, width=560, lines=1)
    for i, layer in enumerate(p.get('layers', [])):
        x = 24 + i*474
        active = p.get('focus') == i
        d.rounded_rectangle((x, 932, x+450, 1048), 9, fill=PANEL, outline=MINT if active else LINE, width=2 if active else 1)
        text(d, (x+16, 943), layer['name'], 18, MINT if active else MUTED, width=416, lines=1)
        text(d, (x+16, 976), layer.get('label'), 23, INK, width=416, lines=1, bold=True)
        text(d, (x+16, 1010), layer.get('detail'), 16, MUTED, width=416, lines=1)
    text(d, (24, 1060), 'Simulation-assisted local perception / actual image requests / no scripted model answers', 15, MUTED, width=1600, lines=1)
    if caption:
        d.rounded_rectangle((55, 730, 1238, 835), 9, fill=BG, outline=MINT)
        text(d, (75, 747), caption, 26, INK, width=1138, lines=2)
    return im

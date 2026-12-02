# insight_kit core — house style for draw.io diagrams (shared by insight-archi / insight-pipe)
import base64, html, math
C = dict(navy='#0E2F99', ink='#0C1A6E', blue='#1A6FE8', sky='#5FA9FD', line='#BBD5F5', tint='#E3EEFF',
         wash='#F2F7FF', white='#FFFFFF', body='#1F2A44', mute='#5B6584', ok='#139B66', warn='#F0A020',
         amber='#F1B33A', bad='#D9233A', pfill='#FFF4DC', pwash='#FFFBF2', ptext='#7A4E00', code='#0B2F72')
FONT = 'Noto Sans'          # set kit.FONT = 'Noto Sans KR' for Korean pages
ICONS = {  # 24x24 stroke icons; add more as plain SVG path data
 'server':'M3 4h18v7H3z M3 13h18v7H3z M7 7.5h.01 M7 16.5h.01', 'cpu':'M6 6h12v12H6z M9 9h6v6H9z M9 2v4 M15 2v4 M9 18v4 M15 18v4 M2 9h4 M2 15h4 M18 9h4 M18 15h4',
 'db':'M4 6c0-1.7 3.6-3 8-3s8 1.3 8 3-3.6 3-8 3-8-1.3-8-3 M4 6v12c0 1.7 3.6 3 8 3s8-1.3 8-3V6 M4 12c0 1.7 3.6 3 8 3s8-1.3 8-3',
 'user':'M12 3a4 4 0 1 0 0 8a4 4 0 0 0 0-8 M5 21v-2a5 5 0 0 1 5-5h4a5 5 0 0 1 5 5v2', 'camera':'M3 8h3l2-3h8l2 3h3v11H3z M12 10a3.5 3.5 0 1 0 0 7a3.5 3.5 0 0 0 0-7',
 'cloud':'M7 18a4.5 4.5 0 0 1-.5-9A6 6 0 0 1 18 10.5 3.8 3.8 0 0 1 17.5 18z', 'check':'M5 12l5 5L20 7', 'shield':'M12 3l8 3v6c0 4.5-3.4 8-8 9-4.6-1-8-4.5-8-9V6z M9 12l2 2 4-4',
 'chart':'M4 20h16 M7 20v-6 M12 20V6 M17 20v-9', 'file':'M6 3h8l4 4v14H6z M14 3v4h4 M9 13h6 M9 17h6', 'sliders':'M4 6h10 M18 6h2 M4 12h4 M12 12h8 M4 18h12 M16 4v4 M10 10v4 M18 16v4',
 'bolt':'M13 3L5 14h6l-1 7 8-11h-6z', 'search':'M10 4a6 6 0 1 0 0 12a6 6 0 0 0 0-12 M15 15l5 5', 'spark':'M12 3v4 M12 17v4 M3 12h4 M17 12h4 M6 6l2.5 2.5 M15.5 15.5L18 18 M18 6l-2.5 2.5 M8.5 15.5L6 18',
 'monitor':'M3 5h18v11H3z M8 20h8 M12 16v4', 'flow':'M5 3h4v4H5z M15 17h4v4h-4z M7 7v5h10v5', 'book':'M4 5a2 2 0 0 1 2-2h13v16H6a2 2 0 0 0-2 2z M4 19V5 M9 8h6',
 'globe':'M12 3a9 9 0 1 0 0 18a9 9 0 0 0 0-18 M3 12h18 M12 3c3 3 3 15 0 18 M12 3c-3 3-3 15 0 18', 'code':'M8 7l-5 5 5 5 M16 7l5 5-5 5 M14 4l-4 16',
 'box':'M12 3l8 4.5v9L12 21l-8-4.5v-9z M12 12l8-4.5 M12 12v9 M12 12L4 7.5', 'clock':'M12 3a9 9 0 1 0 0 18a9 9 0 0 0 0-18 M12 7v5l3 2', 'flag':'M5 21V4 M5 5h12l-2 4 2 4H5', 'plus':'M12 5v14 M5 12h14'}
EDGES = {  # kind: (color, width, dashed)
 'data':(C['blue'],2.5,0), 'ctrl':(C['navy'],3,0), 'async':(C['sky'],2.5,1), 'opt':(C['navy'],2,1),
 'ok':(C['ok'],3,0), 'retry':(C['warn'],3,0), 'fail':(C['bad'],3,0), 'loop':(C['sky'],5,0)}

def tw(s, fs, bold=1):       # estimated text width in px (CJK counts double)
    plain = html.unescape(__import__('re').sub(r'<[^>]+>', '', s))
    return sum(2 if ord(ch) > 0x2E7F else 1 for ch in plain) * fs * (0.6 if bold else 0.54)

class Page:
    def __init__(s, pid, name, w=1600, h=1000):
        s.pid, s.name, s.w, s.h = pid, name, w, h
        s.cells, s.geo, s.panels, s.edges, s.n, s.letter = [], {}, [], [], 0, 0
    def _font(s):
        src = 'fontSource=https%3A%2F%2Ffonts.googleapis.com%2Fcss%3Ffamily%3DNoto%2BSans%3Awght%40400%3B700;' if FONT == 'Noto Sans' else ''
        return f'fontFamily={FONT};{src}'
    def _add(s, id, style, x, y, w, h, value='', parent=None, fs=0, bold=0):
        s.n += 1; id = id or f'{s.pid}_c{s.n}'
        assert id not in s.geo, f'duplicate id {id}'
        s.geo[id] = dict(parent=parent, x=x, y=y, w=w, h=h, value=value, fs=fs, bold=bold)
        s.cells.append(f'<mxCell id="{id}" value="{html.escape(value, quote=True)}" style="{style}" vertex="1" parent="{parent or s.pid + "-1"}">'
                       f'<mxGeometry x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" as="geometry"/></mxCell>')
        return id
    def box(s, x, y, w, h, text='', id=None, parent=None, fill=C['white'], stroke=C['line'], sw=1.5, arc=8,
            fs=13, bold=1, fc=C['ink'], dashed=0, extra=''):
        st = (f'rounded=1;arcSize={arc};whiteSpace=wrap;html=1;fillColor={fill};strokeColor={stroke};strokeWidth={sw};{s._font()}'
              f'fontSize={fs};fontStyle={bold};fontColor={fc};' + ('dashed=1;dashPattern=4 3;' if dashed else '') + extra)
        return s._add(id, st, x, y, w, h, text, parent, fs if text else 0, bold)
    def text(s, x, y, w, h, text, id=None, parent=None, fs=13, fc=C['body'], bold=0, align='left', valign='middle'):
        st = (f'text;html=1;strokeColor=none;fillColor=none;whiteSpace=wrap;overflow=visible;{s._font()}fontSize={fs};'
              f'fontColor={fc};align={align};verticalAlign={valign};spacing=0;fontStyle={bold};')
        return s._add(id, st, x, y, w, h, text, parent, fs, bold)
    def icon(s, name, x, y, size=16, color=C['navy'], parent=None, id=None):
        svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="{color}" '
               f'stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="{ICONS.get(name, ICONS["box"])}"/></svg>')
        st = 'shape=image;html=1;imageAspect=1;aspect=fixed;image=data:image/svg+xml,' + base64.b64encode(svg.encode()).decode() + ';'
        return s._add(id, st, x, y, size, size, '', parent)
    def edge(s, src, tgt, kind='data', label='', exit=None, entry=None, pts=(), id=None, badge=False, both=False, style='orthogonalEdgeStyle'):
        col, sw, dash = EDGES[kind]; s.n += 1; id = id or f'{s.pid}_e{s.n}'
        if badge and not label: label = chr(65 + s.letter); s.letter += 1      # auto letters A, B, C…
        lab = (f'fontColor=#FFFFFF;labelBackgroundColor={col};labelBorderColor={col};spacing=2;spacingLeft=4;spacingRight=4;' if badge
               else f'fontColor={col if kind in ("ok", "fail") else C["ink"]};labelBackgroundColor=#FFFFFF;spacing=4;')
        st = (f'html=1;rounded=1;endArrow=block;endFill=1;endSize=6;edgeStyle={style};strokeWidth={sw};strokeColor={col};'
              + ('dashed=1;dashPattern=6 4;' if dash else '') + ('startArrow=block;startFill=1;startSize=6;' if both else '')
              + f'{s._font()}fontSize=13;fontStyle=1;' + lab)
        if exit: st += f'exitX={exit[0]};exitY={exit[1]};exitDx=0;exitDy=0;exitPerimeter=0;'
        if entry: st += f'entryX={entry[0]};entryY={entry[1]};entryDx=0;entryDy=0;entryPerimeter=0;'
        arr = ('<Array as="points">' + ''.join(f'<mxPoint x="{x}" y="{y}"/>' for x, y in pts) + '</Array>') if pts else ''
        s.edges.append((id, src, tgt))
        s.cells.append(f'<mxCell id="{id}" value="{html.escape(label, quote=True)}" style="{st}" edge="1" parent="{s.pid}-1" source="{src}" '
                       f'target="{tgt}"><mxGeometry relative="1" as="geometry">{arr}</mxGeometry></mxCell>')
        return label
    # ---------- shared components ----------
    def title(s, title, sub='', badge=None):
        """badge=None → hero title (short 'A → B → C' formula). badge='Pipeline' → pill + sentence title. Returns content y."""
        if badge:
            bw = tw(badge, 16) + 60
            s.box((s.w - bw) / 2, 16, bw, 32, badge, fill=C['blue'], stroke='none', sw=0, arc=50, fs=16, fc='#FFFFFF')
            s.text(100, 56, s.w - 200, 52, title, fs=34, fc=C['ink'], bold=1, align='center')
            s.text(100, 106, s.w - 200, 28, sub, fs=18, fc=C['body'], align='center'); return 160
        s.text(200, 6, s.w - 400, 72, title, fs=50, fc=C['ink'], bold=1, align='center')
        s.text(100, 80, s.w - 200, 30, sub, fs=19, fc=C['ink'], bold=1, align='center'); return 130
    def panel(s, x, y, w, h, title='', icon=None, chip=None, kind='head', parent=None, id=None):
        """kind: head (navy header band, white body) | soft (pale zone) | focus (blue outline) | prop (amber dashed = proposed).
        Children use coordinates relative to the panel. Body starts at y=58 (head) or y=48 (others)."""
        fill, stroke, sw = {'head': (C['white'], C['line'], 1.5), 'soft': (C['wash'], C['line'], 1.5),
                            'focus': (C['white'], C['blue'], 2), 'prop': (C['pwash'], C['warn'], 1.5)}[kind]
        p = s.box(x, y, w, h, id=id, parent=parent, fill=fill, stroke=stroke, sw=sw, dashed=kind == 'prop'); s.panels.append(p)
        tx = 16
        if kind == 'head':
            s.box(0, 0, w, 46, parent=p, fill=C['navy'], stroke='none', sw=0, arc=14)
            s._add(None, f'rounded=0;html=1;fillColor={C["navy"]};strokeColor=none;', 0, 23, w, 23, parent=p)
            if icon: s.icon(icon, 14, 9, 28, '#FFFFFF', p); tx = 52
            s.text(tx, 0, w - tx - (tw(chip, 12) + 36 if chip else 12), 46, title, parent=p, fs=17, fc='#FFFFFF', bold=1)
            if chip: cw = tw(chip, 12) + 24; s.box(w - cw - 12, 11, cw, 24, chip, parent=p, fill='none', stroke='#FFFFFF', arc=50, fs=12, fc='#FFFFFF')
        elif title:
            fc = C['ptext'] if kind == 'prop' else C['ink']
            if icon: s.icon(icon, 16, 11, 26, fc if kind == 'prop' else C['navy'], p); tx = 50
            s.text(tx, 8, w - tx - (tw(chip, 12) + 36 if chip else 12), 32, title, parent=p, fs=18, fc=fc, bold=1)
            if chip:
                cw = tw(chip, 12) + 24
                s.box(w - cw - 16, 12, cw, 24, chip, parent=p, fill=C['pfill'] if kind == 'prop' else C['white'],
                      stroke=C['warn'] if kind == 'prop' else C['line'], sw=1.2, arc=50, fs=12, fc=fc)
        return p
    def bullets(s, parent, x, y, w, items, fs=13.5, gap=26, icon='check'):
        for it in items:
            lines = max(1, math.ceil(tw(it, fs, 0) / (w - 24)))
            s.icon(icon, x, y + 2, 16, C['blue'], parent); s.text(x + 24, y, w - 24, 20 * lines, it, parent=parent, fs=fs)
            y += gap + 18 * (lines - 1)
        return y
    def chips(s, parent, x, y, maxw, items, kind='tech'):
        """Wrapping pill row. kind: tech (white) | key (tint) | prop (amber dashed). Returns y below the last row."""
        fill, stroke, fc = {'tech': (C['white'], C['line'], C['ink']), 'key': (C['tint'], C['line'], C['ink']), 'prop': (C['pfill'], C['warn'], C['ptext'])}[kind]
        cx = x
        for it in items:
            cw = tw(it, 11.5) + 20
            if cx + cw > x + maxw and cx > x: cx, y = x, y + 28
            s.box(cx, y, cw, 22, it, parent=parent, fill=fill, stroke=stroke, sw=1.2, arc=50, fs=11.5, fc=fc, dashed=kind == 'prop'); cx += cw + 6
        return y + 30
    def pill(s, parent, x, y, w, text, h=40):          # outcome / role pill at the foot of a panel
        return s.box(x, y, w, h, text, parent=parent, fill=C['tint'], arc=50, fs=14)
    def legend(s, y, text, abbr='', title='How to read this diagram', h=None):
        """Full-width reading guide: 2–4 sentences that follow the edge letters / stage numbers, then abbreviations."""
        lines = math.ceil(tw(text, 14, 0) / (s.w - 130)); h = h or 70 + lines * 22 + (30 if abbr else 0)
        p = s.panel(40, y, s.w - 80, h, title, icon='book', kind='soft')
        s.text(24, 48, s.w - 128, lines * 22, text, parent=p, fs=14, valign='top')
        if abbr: s.text(24, h - 32, s.w - 128, 20, abbr, parent=p, fs=12, fc=C['mute'])
        return y + h
    # ---------- output + checks ----------
    def abs(s, id):
        g = s.geo[id]; x, y = g['x'], g['y']
        while g['parent']: g = s.geo[g['parent']]; x += g['x']; y += g['y']
        return x, y
    def lint(s):
        out = []
        for id, g in s.geo.items():
            x, y = s.abs(id)
            if not g['parent'] and (x < 0 or x + g['w'] > s.w + .5): out.append(f'{id}: outside page width')
            if g['parent']:
                pg = s.geo[g['parent']]
                if g['x'] < -1 or g['y'] < -1 or g['x'] + g['w'] > pg['w'] + 1 or g['y'] + g['h'] > pg['h'] + 1: out.append(f'{id}: spills out of parent {g["parent"]} ("{g["value"][:30]}")')
            if g['fs'] and g['value']:
                need = max(tw(part, g['fs'], g['bold']) for part in g['value'].split('<br>'))
                rows = math.ceil(need / max(g['w'] - 8, 1)) + g['value'].count('<br>')
                if rows * g['fs'] * 1.3 > g['h'] + 4: out.append(f'{id}: text overflow ("{g["value"][:40]}") needs ~{need:.0f}px, has {g["w"]:.0f}x{g["h"]:.0f}')
        for i, a in enumerate(s.panels):
            for b in s.panels[i + 1:]:
                if s.geo[a]['parent'] != s.geo[b]['parent']: continue
                (ax, ay), (bx, by) = s.abs(a), s.abs(b); A, B = s.geo[a], s.geo[b]
                if ax < bx + B['w'] and bx < ax + A['w'] and ay < by + B['h'] and by < ay + A['h']: out.append(f'panels overlap: {a} / {b}')
        for id, src, tgt in s.edges:
            if src not in s.geo or tgt not in s.geo: out.append(f'edge {id}: missing endpoint {src}->{tgt}')
        return out
    def xml(s):
        h = max([s.abs(i)[1] + g['h'] for i, g in s.geo.items() if not g['parent']] + [0]) + 40
        return (f'<diagram id="{s.pid}" name="{html.escape(s.name, quote=True)}"><mxGraphModel dx="0" dy="0" grid="1" gridSize="10" guides="1" tooltips="1" '
                f'connect="1" arrows="1" fold="1" page="1" pageScale="1" pageWidth="{s.w}" pageHeight="{int(h)}" math="0" shadow="0" background="#FFFFFF">'
                f'<root><mxCell id="{s.pid}-0"/><mxCell id="{s.pid}-1" parent="{s.pid}-0"/>' + ''.join(s.cells) + '</root></mxGraphModel></diagram>')

def save(path, pages):
    import xml.dom.minidom as md
    doc = f'<mxfile host="app.diagrams.net" agent="Claude" pages="{len(pages)}">' + ''.join(p.xml() for p in pages) + '</mxfile>'
    md.parseString(doc)                               # raises if the XML is malformed
    open(path, 'w', encoding='utf-8').write(doc)
    for p in pages:
        for w in p.lint(): print(f'[lint:{p.name}] {w}')

# ---------- insight-archi components ----------
def service(p, parent, x, y, w, h, title, port=None, icon='server', does=(), tech=(), id=None):
    """Service card: navy header (name + port chip), 'what it does' bullets, tech chips. Returns id."""
    c = p.panel(x, y, w, h, title, icon=icon, chip=port, kind='head', parent=parent, id=id)
    ny = p.bullets(c, 16, 58, w - 32, does, gap=24)
    if tech: p.chips(c, 14, ny + 4, w - 28, tech)
    return c
def card(p, parent, x, y, w, h, title, lines=(), icon='box', tech=(), kind='head', id=None):
    """Small white card for a dependency / device / shared module: icon + bold title, bold line, muted line, optional chips."""
    prop = kind == 'prop'
    c = p.box(x, y, w, h, id=id, parent=parent, fill=C['white'], stroke=C['warn'] if prop else C['line'], dashed=prop); p.panels.append(c)
    p.icon(icon, 12, 12, 26, C['ptext'] if prop else C['navy'], c)
    p.text(46, 10, w - 56, 30, title, parent=c, fs=15, fc=C['ptext'] if prop else C['ink'], bold=1)
    ny = 46
    for i, ln in enumerate(lines):
        p.text(12, ny, w - 24, 20, ln, parent=c, fs=12.5 if i == 0 and len(lines) > 1 else 12, fc=C['ink'] if i == 0 and len(lines) > 1 else C['mute'], bold=int(i == 0 and len(lines) > 1)); ny += 22
    if tech: p.chips(c, 12, ny + 4, w - 24, tech, kind='prop' if prop else 'tech')
    return c
def band(p, y, h, title, cards, kind='soft', chip=None, icon='box', id=None):
    """Full-width row of equal cards: kind='soft' → shared/ops layer, kind='prop' → proposed additions (amber dashed).
    cards = [dict(title=, lines=[], icon=, tech=[])]. Returns y below the band."""
    b = p.panel(40, y, p.w - 80, h, title, icon='plus' if kind == 'prop' else icon, chip=chip, kind=kind, id=id)
    n = len(cards); cw = (p.w - 80 - 16 * (n + 1)) / n
    for i, cd in enumerate(cards):
        card(p, b, 16 + i * (cw + 16), 48, cw, h - 64, cd['title'], cd.get('lines', ()), cd.get('icon', 'box'), cd.get('tech', ()), kind='prop' if kind == 'prop' else 'head')
    return y + h

# ---------- insight-pipe components ----------
def stages(p, y, h, items, gap=40):
    """Numbered stage columns, left → right, joined by thick sky arrows.
    items = [dict(title=, scope=, desc=, tools=[], out=, id=)] — returns list of ids. Put a hero visual in each column at y=104..(h-190)."""
    n = len(items); cw = (p.w - 80 - gap * (n - 1)) / n; ids = []
    for i, it in enumerate(items):
        c = p.box(40 + i * (cw + gap), y, cw, h, id=it.get('id')); p.panels.append(c); ids.append(c)
        p.box(0, 0, cw, 56, parent=c, fill=C['navy'], stroke='none', sw=0, arc=14)
        p._add(None, f'rounded=0;html=1;fillColor={C["navy"]};strokeColor=none;', 0, 28, cw, 28, parent=c)
        p.text(14, 0, cw - 28, 56, f'<span style="font-size:26px">{i + 1}</span> · {it["title"]}', parent=c, fs=19, fc='#FFFFFF', bold=1)
        if it.get('scope'): sw_ = min(tw(it['scope'], 12.5) + 28, cw - 24); p.box((cw - sw_) / 2, 68, sw_, 26, it['scope'], parent=c, fill=C['tint'], sw=1.2, arc=50, fs=12.5)
        if it.get('desc'): p.text(14, h - 180, cw - 28, 54, it['desc'], parent=c, fs=12, fc=C['mute'], align='center')
        if it.get('tools'):
            tot = sum(tw(t, 11.5) + 26 for t in it['tools']) - 6; p.chips(c, max(12, (cw - tot) / 2), h - 118, cw - 24, it['tools'])
        if it.get('out'): p.pill(c, 16, h - 56, cw - 32, '→ ' + it['out'])
    for a, b in zip(ids, ids[1:]):
        p.n += 1
        p.cells.append(f'<mxCell id="{p.pid}_f{p.n}" style="edgeStyle=none;html=1;shape=flexArrow;endWidth=18;endSize=7;width=10;fillColor={C["sky"]};strokeColor=none;'
                       f'exitX=1;exitY=0.5;exitDx=0;exitDy=0;entryX=0;entryY=0.5;entryDx=0;entryDy=0;" edge="1" parent="{p.pid}-1" source="{a}" target="{b}"><mxGeometry relative="1" as="geometry"/></mxCell>')
    return ids
def decision(p, x, y, w, title, sub, outcomes, icon='shield', id=None):
    """Gate / verification box with 2–3 coloured outcomes. outcomes = [(label, 'ok'|'warn'|'bad', note)]. Returns id (h=180)."""
    d = p.panel(x, y, w, 180, kind='focus', id=id)
    p.icon(icon, w / 2 - tw(title, 18) / 2 - 36, 12, 26, C['navy'], d)
    p.text(0, 8, w, 34, title, parent=d, fs=18, fc=C['ink'], bold=1, align='center'); p.text(0, 42, w, 22, sub, parent=d, fs=12, fc=C['mute'], align='center')
    n = len(outcomes); ow = (w - 32 - 14 * (n - 1)) / n
    for i, (lab, k, note) in enumerate(outcomes):
        ox = 16 + i * (ow + 14); mark = {'ok': '✓ ', 'warn': '! ', 'bad': '✕ '}[k]
        p.box(ox, 74, ow, 38, mark + lab, parent=d, fill={'ok': C['ok'], 'warn': C['amber'], 'bad': C['bad']}[k], stroke='none', sw=0, arc=14, fs=15, fc='#FFFFFF')
        p.text(ox, 120, ow, 36, note, parent=d, fs=12, fc=C['mute'], align='center')
    return d
def strip(p, y, steps, label=''):
    """Navy summary ribbon: the whole pipeline in 4–5 verbs (optionally with a time budget). steps = [(title, sub, icon)]. Returns y below."""
    if label: p.text(44, y, p.w - 88, 24, label, fs=14, fc=C['ink'], bold=1); y += 30
    r = p.box(140, y, p.w - 280, 70, fill=C['navy'], stroke='none', sw=0, arc=50); p.panels.append(r)
    n = len(steps); sw_ = (p.w - 280 - 60) / n
    for i, (t, sub, ic) in enumerate(steps):
        x = 30 + i * sw_
        p._add(None, 'ellipse;html=1;fillColor=#FFFFFF;strokeColor=none;', x, 10, 50, 50, parent=r); p.icon(ic, x + 12, 22, 26, C['navy'], r)
        p.text(x + 64, 10, sw_ - 100, 26, t, parent=r, fs=18, fc='#FFFFFF', bold=1); p.text(x + 64, 36, sw_ - 100, 22, sub, parent=r, fs=13, fc='#C9D6F2')
        if i < n - 1: p.text(x + sw_ - 40, 14, 30, 40, '›', parent=r, fs=30, fc='#8FB4F0', bold=1, align='center')
    return y + 70
def bars(p, parent, x, y, w, rows, kpi=None, unit='', vmax=100):
    """Baseline-vs-ours horizontal bars. rows = [(label, baseline, ours)]; kpi draws a red target line. Returns y below."""
    lw, bw = 150, w - 220
    for label, base, ours in rows:
        p.text(x, y + 10, lw, 30, label, parent=parent, fs=15, fc=C['ink'], bold=1)
        for j, (v, col) in enumerate(((base, C['line']), (ours, C['blue']))):
            p._add(None, f'rounded=1;arcSize=10;html=1;fillColor={col};strokeColor=none;', x + lw, y + j * 30, bw * v / vmax, 26, parent=parent)
            p.text(x + lw + bw * v / vmax + 10, y + j * 30, 60, 26, f'{v}{unit}', parent=parent, fs=14, fc=C['blue'] if j else C['mute'], bold=1)
        y += 76
    if kpi:
        kx = x + lw + bw * kpi / vmax
        p._add(None, f'rounded=0;html=1;fillColor={C["bad"]};strokeColor=none;', kx, y - 76 * len(rows) - 14, 2, 76 * len(rows) + 6, parent=parent)
        p.text(kx - 60, y - 76 * len(rows) - 36, 120, 20, f'KPI ≥ {kpi}{unit}', parent=parent, fs=12, fc=C['bad'], bold=1, align='center')
    return y

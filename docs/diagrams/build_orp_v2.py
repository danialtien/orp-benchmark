from insight_kit import *

# ======================= Page 1 · Kiến trúc =======================
p = Page('arch', '1 · Kiến trúc ORP v2')
y = p.title('Galleries <font color="#5FA9FD">→</font> Models <font color="#5FA9FD">→</font> Evidence',
            'ORP v2 (phương án B) · nhánh mới trong ORP_release · gói KSC giữ nguyên')
H = 500
u = p.panel(40, y, 180, H, 'Người dùng', kind='soft', id='z_user')
p.icon('user', 66, 70, 48, C['blue'], u)
p.text(14, 140, 152, 60, 'tools/run_v2.py<br>tools/run_config.py', parent=u, fs=12, fc=C['mute'], align='center')
p.pill(u, 14, H - 60, 152, 'CLI · 6 lệnh')

z1 = p.panel(260, y, 640, H, 'orp2/ · lớp đánh giá mới', icon='code', chip='NumPy · 24 test', kind='soft', id='z_orp2')
service(p, z1, 16, 52, 608, 200, 'Scorer · orp2.cli.score', 'metrics.json', 'search',
        ['Chấm 1 model trên 1 gallery, giữ query_pid', 'clean + 15 ô che + 32 ô suy giảm', 'Kiểm cổng R@1 sạch (G2) → gate.json'],
        ['rank_metrics', 'features.npz'], id='s_score')
card(p, z1, 16, 270, 192, 100, 'Adapters', ['models.yaml', 'sar_person · factory'], 'box', id='s_adapt')
card(p, z1, 224, 270, 192, 100, 'Degradation', ['blur · downscale', 'JPEG · noise × 8'], 'sliders', id='s_deg')
card(p, z1, 432, 270, 192, 100, 'NOMAD matching', ['activity · altitude', 'crop size'], 'camera', id='s_nomad')
card(p, z1, 16, 384, 296, 100, 'Analyzer · cli.analyze', ['AUC_abs(mINP) + CI', 'decompose · tau · G1–G4'], 'chart', id='s_an')
card(p, z1, 328, 384, 296, 100, 'Remedies · cli.remedies', ['DBA · aQE · k-reciprocal', 'flip TTA'], 'spark', id='s_rem')

z2 = p.panel(940, y, 400, H, 'sar_person · lõi KSC', icon='server', chip='PyTorch', kind='soft', id='z_core')
service(p, z2, 16, 52, 368, 230, 'Trainer · train_dataset', 'C1 opt-in', 'cpu',
        ['SDM + ID + MLM, PK sampler', '--hp-loss-weight (mặc định 0)', '12 config IRRA: PK · C1 · ±occ'],
        ['encoders.py', 'hardest_positive'], id='s_train')
card(p, z2, 16, 300, 368, 90, 'eval_protocol · eval_sets', ['rank_metrics dùng chung với KSC'], 'file', id='s_eval')
card(p, z2, 16, 400, 368, 84, 'occlude_bench · ogor', ['45 gallery che của bài KSC'], 'shield', id='s_occ')

z3 = p.panel(1380, y, 180, H, 'Ngoài repo', kind='soft', id='z_ext')
card(p, z3, 10, 48, 160, 140, '3rd-party', ['RDE', 'TBPS-CLIP · RaSa'], 'globe', id='x_tp')
card(p, z3, 10, 204, 160, 130, 'Dataset/', ['CUHK · ICFG', 'RSTP · NOMAD'], 'db', id='x_ds')
card(p, z3, 10, 350, 160, 134, '../IRRA', ['logs/CUHK_PEDES', 'best.pth'], 'box', id='x_irra')

p.edge('z_user', 's_score', 'data', badge=True, exit=(1, .25), entry=(0, .5))                     # A
p.edge('s_score', 's_adapt', 'data', badge=True, exit=(.15, 1), entry=(.5, 0))                    # B
p.edge('s_adapt', 'x_tp', 'opt', badge=True, exit=(.5, 1), entry=(0, .5),
       pts=[(380, y + H + 22), (1360, y + H + 22), (1360, y + 118)])                            # C
p.edge('s_train', 's_adapt', 'ctrl', badge=True, exit=(0, .8), entry=(1, .5),
       pts=[(920, y + 236), (920, y + 320)])                                                     # D
p.edge('s_score', 's_eval', 'data', badge=True, exit=(1, .75), entry=(0, .5),
       pts=[(930, y + 202), (930, y + 395)])                                                     # E
p.edge('s_an', 's_rem', 'async', badge=True, exit=(1, .5), entry=(0, .5))                        # F
p.edge('z_user', 's_an', 'async', badge=True, exit=(1, .85), entry=(0, .5))                      # G
y2 = band(p, y + H + 50, 180, 'Lớp dùng chung · cấu hình và đầu ra', [
    dict(title='orp_v2.yaml', lines=['kế hoạch đăng ký trước', 'endpoint, cổng G1–G4'], icon='flag'),
    dict(title='models.yaml', lines=['27 model + cổng R@1', 'trạng thái verified/pending'], icon='file'),
    dict(title='runs_v2/', lines=['model/benchmark/ô', 'metrics + features'], icon='db'),
    dict(title='results_v2/', lines=['summary · h2 · tau', 'report.md'], icon='chart')])
y3 = band(p, y2 + 18, 180, 'Còn thiếu trước khi chạy', [
    dict(title='Weights', lines=['chạy fetch_third_party.ps1', 'RDE 6.41 GB · Drive'], icon='cloud'),
    dict(title='Adapter TBPS-CLIP · RaSa', lines=['hiện là stub', 'RDE: chưa qua cổng'], icon='code'),
    dict(title='C1 trong code RDE', lines=['bản vá chưa viết', 'cần code thật (đã clone)'], icon='bolt'),
    dict(title='Môi trường GPU', lines=['torch test C1 chưa chạy', 'checkpoint KSC chưa gom'], icon='cpu')],
    kind='prop', chip='chưa hoàn tất')
p.legend(y3 + 18,
         'Nhà nghiên cứu gọi run_v2.py để chấm điểm (A). Scorer lấy model qua adapter (B); model bên ngoài nạp code từ third_party (C), '
         'model của nhóm lấy checkpoint từ trainer có C1 (D). Xếp hạng và metric dùng đúng rank_metrics của bài KSC (E). '
         'Analyzer tính endpoint, phân tách và cổng; remedies đọc lại features để chấm lại (F, G).',
         'ORP = Occlusion Retention Protocol · C1 = hardest-positive loss · DBA = database-side augmentation · aQE = alpha query expansion · '
         'TTA = test-time augmentation · CI = khoảng tin cậy bootstrap', title='Cách đọc sơ đồ')

# ======================= Page 2 · Pipeline =======================
q = Page('pipe', '2 · Pipeline phương án B')
y = q.title('Từ <font color="#1A6FE8">gallery bị che</font> đến kết luận <font color="#1A6FE8">có khoảng tin cậy</font>',
            'Mỗi model phải tái lập R@1 sạch trước (G2); mọi kết luận dựa trên bootstrap theo danh tính', badge='Pipeline')
ids = stages(q, y, 400, [
    dict(id='st1', title='Dựng gallery', scope='orp2.degradation · KSC', desc='clean · 15 ô che · 32 ô suy giảm · NOMAD khớp', tools=['occlude_bench', 'PIL'], out='Manifests'),
    dict(id='st2', title='Chấm điểm', scope='orp2.cli.score', desc='5–6 model qua adapter, cùng rank_metrics', tools=['adapters', 'gate'], out='metrics + features'),
    dict(id='st3', title='Biện pháp', scope='remedies · trainer', desc='Không train: DBA, aQE, k-recip., flip · Có train: C1', tools=['rerank', 'C1'], out='Model mới để chấm'),
    dict(id='st4', title='Phân tích', scope='orp2.cli.analyze', desc='Endpoint, phân tách log Div, Kendall tau', tools=['bootstrap', 'null k'], out='report.md + G1–G4')])
vis = {'st1': ['clean', 'che', 'suy giảm'], 'st2': ['R@1', 'mAP', 'mINP'], 'st3': ['DBA', 'aQE', 'C1'], 'st4': ['k', 'deg', 'excess']}
for i in ids:
    cw = q.geo[i]['w']; bw = (cw - 32 - 2 * 10) / 3
    for j, t in enumerate(vis[i]):
        q.box(16 + j * (bw + 10), 112, bw, 84, t, parent=i, fill=C['tint'] if j < 2 else C['white'],
              stroke=C['blue'], arc=6, fs=13, fc=C['code'])
yv = y + 400 + 60
decision(q, 560, yv, 480, 'Cổng G2 · tái lập R@1 sạch', '|R@1 − công bố| trên CUHK-PEDES',
         [('≤ tol', 'ok', 'chấm toàn lưới'), ('lệch', 'warn', 'sửa adapter (≤ 2 lần)'), ('không tái lập', 'bad', 'loại khỏi bảng')], id='gate')
rep = q.panel(40, yv, 400, 180, 'Model bị loại', icon='flag', id='rep')
q.bullets(rep, 16, 58, 368, ['Ghi lý do trong gate.json', 'Không đưa số vào bảng nào'], gap=24)
dat = q.panel(1120, yv, 440, 180, 'Dữ liệu sinh ra', icon='db', id='dat')
q.bullets(dat, 16, 58, 408, ['runs_v2/&lt;model&gt;/&lt;bench&gt;/&lt;ô&gt;', 'features.npz cho remedies, null nhiễu'], gap=24)
q.edge('st2', 'gate', 'ctrl', 'R@1 sạch', exit=(.5, 1), entry=(.5, 0))
q.edge('gate', 'st3', 'ok', 'qua', exit=(.85, 0), entry=(.5, 1), pts=[(968, yv - 26), (q.abs('st3')[0] + q.geo['st3']['w'] / 2, yv - 26)])
q.edge('gate', 'st2', 'retry', 'sửa ≤ 2', exit=(.125, 0), entry=(.3, 1), pts=[(620, yv - 40), (q.abs('st2')[0] + q.geo['st2']['w'] * .3, yv - 40)])
q.edge('gate', 'rep', 'fail', 'loại', exit=(0, .55), entry=(1, .55))
q.edge('gate', 'dat', 'async', 'lưu', exit=(1, .55), entry=(0, .55))
ys = strip(q, yv + 216, [('Dựng', 'một lần / benchmark', 'file'), ('Chấm', '~1–2 GPU-h / model', 'search'),
                         ('Chữa', '12 run IRRA ~20 GPU-h', 'bolt'), ('Phân tích', 'CPU · B = 2000', 'chart')],
           label='Ngân sách (ước tính, chưa đo)')
g = q.panel(40, ys + 30, q.w - 80, 150, 'Các cổng quyết định của bài', icon='shield', kind='soft', id='gates')
q.chips(g, 24, 60, q.w - 140, ['G1 · excess che > suy giảm (CI > 0, ≥ 4 model)', 'G2 · R@1 sạch trong tol',
                               'G3 · C1: ΔAUC_abs(mINP) CI > 0, R@1 sạch giảm ≤ 1', 'G4 · OOF > +0.34 và ≥ 0 trên NOMAD khớp'], kind='key')
q.chips(g, 24, 100, q.w - 140, ['G1 trượt → khung "suy giảm phần đuôi"', 'G3 trượt → C1 là kết quả âm'], kind='prop')
q.legend(ys + 200,
         'Đi từ trái sang phải: dựng gallery (1), chấm từng model (2), áp dụng biện pháp (3), phân tích (4). '
         'Sau bước 2, cổng G2 quyết định: tái lập đạt thì chấm toàn lưới và đi tiếp; lệch thì sửa adapter tối đa 2 lần; '
         'không tái lập được thì model bị loại. Ngân sách là ước tính, chưa đo.',
         'AUC_abs = diện tích dưới đường mINP tuyệt đối · OOF = vật che ngoài họ · null k = mô hình rỗng theo số ảnh đúng', title='Cách đọc sơ đồ')

save('orp_v2_system.drawio', [p, q])

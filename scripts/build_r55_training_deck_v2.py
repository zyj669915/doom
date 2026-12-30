"""重新组织五页汇报：已有证据、能力增量、训练机制、文献依据、验收与后续。"""
from pathlib import Path
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'docs/R55-training-plan-v2.pptx'
ASSET=ROOT/'runs/r55-presentation-assets'

def prepare_media():
    clip = ASSET / 'R34-existing-demo-silent.mp4'
    poster = ASSET / 'R34-poster.png'
    if clip.is_file() and poster.is_file():
        return
    source = ROOT / 'runs/r34-final/R34-live.mp4'
    if not source.is_file():
        raise FileNotFoundError(f'需要历史 R34 视频或已生成的素材目录 {ASSET}')
    import cv2
    ASSET.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(source))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or fps <= 0:
            raise OSError(source)
        cap.set(cv2.CAP_PROP_POS_MSEC, 18000)
        ok, frame = cap.read()
        if not ok:
            raise OSError('无法读取 R34 视频第 18 秒')
        h, w = frame.shape[:2]
        scale = min(1, 1280 / w)
        size = tuple(int(v * scale) // 2 * 2 for v in (w, h))
        if not clip.exists():
            temp = clip.with_suffix('.partial.mp4')
            writer = cv2.VideoWriter(str(temp), cv2.VideoWriter_fourcc(*'mp4v'), fps, size)
            try:
                if not writer.isOpened():
                    raise OSError(temp)
                for i in range(int(fps * 22)):
                    if i:
                        ok, frame = cap.read()
                        if not ok:
                            raise OSError('R34 视频长度不足 40 秒')
                    writer.write(cv2.resize(frame, size))
            finally:
                writer.release()
            temp.rename(clip)
    finally:
        cap.release()
    if not poster.exists():
        cap = cv2.VideoCapture(str(clip))
        try:
            ok, frame = cap.read()
            if not ok or not cv2.imwrite(str(poster), frame):
                raise OSError(poster)
        finally:
            cap.release()

prepare_media()

prs=Presentation();prs.slide_width=Inches(13.333);prs.slide_height=Inches(7.5)
BG='101923';PANEL='192735';TEXT='F2F6F9';MUTED='B4C3D0';ACCENT='65DBBC'
def text(s,x,y,w,h,value,size=18,color=TEXT,bold=False):
    tf=s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)).text_frame
    tf.word_wrap=True
    for i,line in enumerate(value.split('\n')):
        p=tf.paragraphs[0] if i==0 else tf.add_paragraph()
        p.text=line;p.font.name='Microsoft YaHei';p.font.size=Pt(size)
        p.font.bold=bold;p.font.color.rgb=RGBColor.from_string(color);p.space_after=Pt(9)
    return tf

def panel(s,x,y,w,h,title,body,size=18):
    sh=s.shapes.add_shape(1, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.fill.solid();sh.fill.fore_color.rgb=RGBColor.from_string(PANEL);sh.line.fill.background()
    text(s,x+.22,y+.2,w-.44,.55,title,21,ACCENT,True)
    text(s,x+.22,y+.93,w-.44,h-1.02,body,size)

def slide(n,title,sub,notes):
    s=prs.slides.add_slide(prs.slide_layouts[6]);s.background.fill.solid();s.background.fill.fore_color.rgb=RGBColor.from_string(BG)
    text(s,.55,.3,12,.3,'连接组脑网 · 从受控对准到原场景迁移',11,ACCENT,True)
    text(s,.55,.84,12.2,.68,title,29,TEXT,True)
    text(s,.58,1.6,12.1,.55,sub,15,MUTED)
    text(s,.58,7.12,11,.23,'训练方案  /  2026.12.24  /  连接组计算模型，非活体实验',10,MUTED)
    text(s,12,7.1,.8,.25,f'{n:02d} / 05',10,ACCENT)
    s.notes_slide.notes_text_frame.text=notes
    return s

s=slide(1,'已经能对准，为什么还要训练？','已有演示回答“能不能转过去”；新阶段要回答“换到原游戏场景，还能不能做对”。',
'视频为桌面R34历史文件18—40秒的无声节选。桌面文件与runs/r34-final/R34-live.mp4的SHA256相同：ccbf137c4210556cfe8fc2f6ce9c3ec14844c024b7f454807482c652908bc291，文件修改记录2026-12-19 17:11:25；该时间不是独立的实验发生时间认证。脚本live_aim.py逐帧调用Brain.step；brain_tracking.py将固定投影送入StaticTurnRuntime，固定DNa02差分读出；tracking_cases.act只执行指令及补足时长。rgb-replay.json记录1280个决策复算，最大绝对差2.6481765502683885e-08；本次未重新运行复算。视频为决策步回放、带事后标注，不是实时速度展示。场景含历史人工友军/颜色对照，不作为本轮自然场景验收。')
s.shapes.add_movie(str(ASSET/'R34-existing-demo-silent.mp4'), Inches(.62), Inches(2.25), Inches(7.02), Inches(4.61),poster_frame_image=str(ASSET/'R34-poster.png'),mime_type='video/mp4')
panel(s,7.95,2.25,4.77,2.11,'已有基础：受控房间闭环','看真实渲染画面，输出转向；\n接近中央后能够停止。',18)
panel(s,7.95,4.57,4.77,2.29,'还需证明：脱离熟悉场景','旧演示使用训练见过的房间、角色和距离。\n不能直接代表原地图泛化。',18)
text(s,.68,6.87,7.2,.2,'R34 历史演示 · 文件记录 2026.12.19 · 点击播放 · 非本轮训练成果',10,MUTED)

s=slide(2,'本阶段新增的不是动作，而是适用范围','小目标：在原游戏背景中，仅凭视觉对准可见怪物，并在留出场景稳定停住。',
'这是待验证目标，不是已取得结果。沿用原游戏地图、真实怪物、纹理及HUD，不造队友、不改颜色、不加标记。初期选取可见且运动较少的短片段，保留引擎原行为，不通过修改怪物AI制造静止成绩。若采用关卡或位置筛选，记录筛选条件、受击和遮挡。训练前预先锁定容差、时限、连续保持时长以及目标不可见时的处理。当前候选容差±2度，需要在原引擎上校准后锁定。')
panel(s,.58,2.35,3.85,3.78,'场景发生什么变化？','从受控房间到原地图。\n\n背景纹理、遮挡、目标大小、位置和观察角度发生变化。\n\n原游戏HUD与怪物外观保留。',18)
panel(s,4.74,2.35,3.85,3.78,'第一关刻意不做什么？','只开放转向，暂不组合前进与射击。\n\n先选择目标可见的短片段，减少搜索与快速运动的干扰。\n\n不是完整通关任务。',18)
panel(s,8.9,2.35,3.85,3.78,'怎样才算新增能力？','未见过的位置和背景上，能够对准并保持。\n\n正确监督训练应优于冻结与乱标签对照。\n\n同时检查旧场景能力保留。',18)
text(s,.75,6.38,11.9,.5,'因此，本阶段检验的是“内部训练能否带来视觉定向迁移”，而不是再展示一次已经会的转向。',19,ACCENT,True)

s=slide(3,'训练要改变看图后的反应，而不是替它转向','同一画面反复改变脑内增益，只有输出对视觉状态更合适，才接受更新。',
'仅训练连接组中已有边的正增益，不新增边、不反号，不训练外部识别器、控制器或动作头。运行链为原RGB→固定复眼投影及视觉处理→脑网→固定DNa02读出→原动作接口。离线目标角度仅生成示范/评分，不送入运行链。共享增益是候选降维方法，分组需根据通路和响应检查，不预先承诺16—32组足够。完整递归网络成本不随参数减少等比例下降。短序列模仿不通过不可微游戏引擎反传；优化后需重新运行真实闭环。')
panel(s,.58,2.35,3.85,3.86,'先找出可用的调节通路','小幅扰动候选边组：\n是否能分别影响左右转向？\n中心、空场是否仍能停住？\n\n避免只得到持续向一侧偏转。',18)
panel(s,4.74,2.35,3.85,3.86,'再学习连续纠偏','离线示范：偏左／右时转向，接近中央时减小动作。\n\n用短序列训练已有边的正增益，保留脑状态。\n独立重载并在游戏中复测。',18)
panel(s,8.9,2.35,3.85,3.86,'最后补充自身遇到的状态','让脑网自主运行，采集过冲、欠转和丢失目标的片段。\n\n老师只在离线补标。\n新增片段回到训练集；留出测试不回流。',18)
text(s,.76,6.42,11.85,.48,'运行时始终只有视觉输入；角度标签只能用于离线教学和评分，不能成为自动转向的捷径。',18,ACCENT,True)

s=slide(4,'论文支持这些选择，但没有替我们证明结果','采用与项目约束兼容的方法；不借用额外目标方向，也不把外部模块学习算作脑内学习。',
'本地原文：Cho/Kang/Kim arXiv:2610.10014 §3.1—3.2、附录B；Jin et al. FlyGM arXiv:2602.17997v3 §3.1—3.2、附录G；Wang & Chen FLYNN arXiv:2607.00025 §II-B、II-D。Cho固定拓扑及输入输出映射，随机初始化并训练边权，未直接支持保留原权值和符号。FlyGM固定连接组传播矩阵，训练神经元描述参数及共享更新、编码、解码等组件；附录G共享的是描述参数，不是边增益。FLYNN输入包含通过风向通道提供的目标相对角度，并非仅靠RGB定位。论文结果仅提供方法启发，不是本项目可行性的实证保证。')
xs=[.58,2.64,6.0,9.38];ws=[1.93,3.23,3.25,3.35]
heads=['参考工作','原文实际做法','因此采用什么','哪些不能照搬']
for x,w,h in zip(xs,ws,heads):text(s,x+.08,2.3,w-.16,.5,h,17,ACCENT,True)
rows=[['Cho 等','固定拓扑与输入输出，\n训练边权完成符号任务。','固定感觉与动作接口；\n对照隔离内部训练收益。','不是视觉任务；本项目还要\n保留原边及兴奋／抑制符号。'],['FlyGM','先模仿再强化学习；\n比较同类共享描述参数。','先学示范，再增加难度；\n借鉴低维共享原则。','共享边增益是本项目设计；\n不开放外部编码／解码训练。'],['FLYNN','DAgger收集自主轨迹，\n由老师补标再训练。','针对自主运行中的\n过冲、欠转补充训练状态。','原文输入含目标方向；\n本项目运行只能看图像。']]
for i,row in enumerate(rows):
    y=2.94+i*1.03
    for x,w,value in zip(xs,ws,row):
        sh=s.shapes.add_shape(1,Inches(x),Inches(y),Inches(w),Inches(.91));sh.fill.solid();sh.fill.fore_color.rgb=RGBColor.from_string(PANEL);sh.line.fill.background()
        text(s,x+.1,y+.12,w-.2,.77,value,15)
text(s,.72,6.3,11.95,.6,'当前先验证可控性与模仿学习，不直接上 PPO：否则难以区分“看不懂画面”和“还没学会组合动作”。',18,MUTED)

s=slide(5,'先证明迁移，再把对准接到后续行为上','每增加一项行为，都保留上一阶段的能力检查；不把远期玩法当成本阶段承诺。',
'建议预注册主要指标：在固定时限进入中心容差并持续保持的闭环成功率。配对使用同一测试场景，报告每组完整分母、左右分项、负例误转、过冲、时间、随机种子及不确定性。正确监督/冻结/乱标签使用同一初始化、接口和预定预算；冻结组不更新权重，训练两组匹配优化预算。旧开发集不充当新盲测。当前状态截至本版生成：共享增益敏感性检查完成；人工按钮接口经出生后STOP 10tic预热验证，不能视为脑网自主转向；尚无本方案新的闭环训练成果。共享粗分组主要同向偏置，因此需要细化候选通路并复核后再决定优化试点。')
panel(s,.58,2.3,6.0,3.82,'本阶段如何验收','主指标：限时对准，并连续保持在中央容差内。\n\n同一留出场景比较：正确监督／冻结／乱标签。\n完整报告左右表现、空场误转、过冲和用时。\n\n按地图、录像与位置隔离数据；同时回测旧能力。',18)
panel(s,6.85,2.3,5.9,3.82,'通过以后，下一步是什么？','① 扩大角度、距离、背景与遮挡范围。\n② 跟踪移动目标，检验连续纠偏。\n③ 对准后前进，并在合适距离停下。\n④ 再加入射击与更复杂玩法。\n\n每一步单独训练、单独验收，再组合。',18)
text(s,.74,6.36,11.95,.56,'当前进度：控制检查与人工动作接口校准已做；接下来细化可控通路。新训练效果以留出闭环结果为准。',16,MUTED)
prs.save(OUT)
print(OUT)
print('slides',len(prs.slides),'bytes',OUT.stat().st_size)

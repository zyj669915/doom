"""Render presentation images and animations from retained measurements."""
import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager
from matplotlib import pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageSequence

from evidence_data import BINARY, BUILD, HERE, OUT, rows

FONT='C:/Windows/Fonts/msyh.ttc'
BOLD='C:/Windows/Fonts/msyhbd.ttc'
NAVY='#173247'
BLUE='#227899'
LIGHT='#E9F4F8'
MUTED='#496272'
GOLD='#A75525'
WHITE='#FFFFFF'
BG='#F3F7FA'
font_manager.fontManager.addfont(FONT)
plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,'axes.spines.right':False,
                     'axes.spines.top':False,'lines.linewidth':2,'axes.titlecolor':NAVY,'text.color':NAVY,
                     'axes.labelcolor':NAVY,'xtick.color':MUTED,'ytick.color':MUTED})


def f(size,bold=False):
    return ImageFont.truetype(BOLD if bold else FONT,size)


def label(draw,xy,text,size=24,color=NAVY,bold=False):
    draw.text(xy,text,font=f(size,bold),fill=color)


def canvas(size, title, subtitle):
    im=Image.new('RGB',size,BG)
    d=ImageDraw.Draw(im)
    d.rectangle((0,0,size[0],8),fill=BLUE)
    label(d,(34,25),title,40,bold=True)
    label(d,(36,86),subtitle,22,MUTED)
    return im,d


def card(d,box,title,body):
    d.rounded_rectangle(box,radius=12,fill=WHITE,outline='#C5D9E2',width=2)
    x,y=box[:2]
    label(d,(x+17,y+13),title,24,bold=True)
    for i,line in enumerate(body):
        label(d,(x+17,y+56+31*i),line,20,MUTED)


def arrow(d,a,b):
    d.line([a,b],fill=BLUE,width=5)
    vec=np.asarray(b,dtype=float)-a
    vec/=np.linalg.norm(vec)
    cross=np.array([-vec[1],vec[0]])
    points=[b,tuple(np.asarray(b)-17*vec+8*cross),tuple(np.asarray(b)-17*vec-8*cross)]
    d.polygon(points,fill=BLUE)


def diagram():
    im,d=canvas((1470,614),'冻结 MaleCNS 实时闭环','Doomfly 四细胞固定解码 · E2 CUDA FP64 · 每个游戏 tic 对应 100 ms 神经积分')
    xs=[38,395,752,1109]
    top=146
    bottom=377
    w,h=315,139
    upper=[('01 游戏画面',['ViZDoom 当前 RGB 帧','相同映射传给复眼']),('02 复眼输入',['视柱强度张量','逐 tic 保存数值和摘要']),
           ('03 完整 MaleCNS',['视觉 graded 与 LIF','连续推进膜电位和反馈']),('04 指定下行放电',['DNp20 左右各一','DNpe017 左右各一'])]
    lower=[('08 回到游戏画面',['下一帧成为后续输入','游戏物理执行移动']),('07 下一帧',['捕获实际引擎画面','验证与下一 tic 输入一致']),
           ('06 游戏执行',['记录提交动作和实际动作','记录偏航、位移与弹药']),('05 固定解码器',['转向 · 前进 · 开火','固定平滑、增益和限幅'])]
    for i,x in enumerate(xs):
        card(d,(x,top,x+w,top+h),*upper[i])
        card(d,(x,bottom,x+w,bottom+h),*lower[i])
        if i<3:
            arrow(d,(x+w+5,top+69),(xs[i+1]-5,top+69))
            arrow(d,(xs[i+1]-5,bottom+69),(x+w+5,bottom+69))
    arrow(d,(xs[-1]+w//2,top+h+7),(xs[-1]+w//2,bottom-7))
    arrow(d,(xs[0]+w//2,bottom-7),(xs[0]+w//2,top+h+7))
    label(d,(38,555),'匹配对照　屏蔽解码输入　·　屏蔽执行　·　固定视觉首帧',22,MUTED)
    im.save(OUT/'fig_01_closed_loop_diagram.png')


def frames(path):
    with Image.open(path) as gif:
        return [im.convert('RGB') for im in ImageSequence.Iterator(gif)
                for _ in range(max(1,round(im.info.get('duration',100)/100)))]


def trace(name):
    return rows((BINARY/'trials'/f'{name}.jsonl').read_bytes())


def board_action(d,x,y,r):
    turn,forward,_,fire=r['actual']
    label(d,(x,y),f'第 {r["tic"]:02d} 个 tic   转向 {turn:+.2f}   前进 {forward:.2f}   开火 {int(fire)}',21,bold=True)
    label(d,(x,y+32),f'实际偏航 {r["yaw_delta"]:+.2f}°   位移 {r["move_delta"]:.2f}   下行尖峰 {r["spikes"]}',18,MUTED)


def gifs():
    main='pair1_minus_live'
    log=trace(main)
    base=frames(BUILD/f'{main}.gif')
    out=[]
    for i,row in enumerate(log):
        im,d=canvas((1040,511),'正常组的实时闭环','左侧为引擎画面。右侧为当前神经元尖峰及实际动作。')
        im.paste(base[i].resize((480,360)),(30,117))
        card(d,(532,117,1014,338),f'时窗 {i+1:02d} / 30',
             [f'{name}  {spike} 次尖峰   {rate:.1f} Hz' for name,spike,rate in zip(
                 ('DNp20 右','DNp20 左','DNpe017 左','DNpe017 右'),row['spikes'],row['smoothed_hz'],strict=True)])
        card(d,(532,355,1014,477),'引擎实际执行',[])
        board_action(d,548,408,row)
        out.append(im)
    out[0].save(OUT/'gif_01_normal_closed_loop.gif',save_all=True,append_images=out[1:],duration=155,loop=0)
    for number,tag,art,title,caption in (
        ('02','pair1_minus_execution_zero','pair1_minus_execution_zero','屏蔽执行对照','保留脑和固定读出。对照只向引擎提交零动作。'),
        ('03','pair1_minus_readout_zero','pair1_minus_execution_zero','屏蔽读出对照','四通道输入置零。右侧画面与屏蔽执行组逐帧摘要相同。'),
        ('04','pair1_plus_live','pair1_plus_live','左右镜像对照','目标从左移到右，转向幅度不同；实际偏航未反向。')):
        comp=trace(tag)
        second=frames(BUILD/f'{art}.gif')
        lab=('正常组 -19°', '镜像组 +19°' if number=='04' else '匹配对照组')
        images=[]
        for i,(a,b) in enumerate(zip(log,comp,strict=True)):
            im,d=canvas((1040,560),title,caption)
            for x,seq,t,row in ((30,base,lab[0],a),(530,second,lab[1],b)):
                label(d,(x,120),t,22,bold=True)
                im.paste(seq[i].resize((480,360)),(x,151))
                label(d,(x+2,516),f'{i+1:02d}   转向 {row["actual"][0]:+.2f}   前进 {row["actual"][1]:.2f}   开火 {int(row["actual"][3])}',22)
            images.append(im)
        suffix={'02':'execution_ablation_comparison','03':'readout_ablation_comparison','04':'left_right_mirror'}[number]
        images[0].save(OUT/f'gif_{number}_{suffix}.gif',save_all=True,append_images=images[1:],duration=155,loop=0)


def formula_figure():
    vals=json.loads((BINARY/'decoder_tests.json').read_text(encoding='utf-8'))['cases']
    names=[x['label'] for x in vals]
    mat=np.asarray([x['actual'] for x in vals],float)
    fig,axs=plt.subplots(3,1,figsize=(11,6.8),sharex=True,layout='constrained')
    fig.suptitle('人工尖峰输入复现 Doomfly 解码公式',fontsize=19,ha='left',x=.065,y=1.02)
    for i,(ax,title,unit,kind) in enumerate(zip(axs,('转向','前进','开火'),('°/tic','动作幅度','按键'),(BLUE,BLUE,GOLD),strict=True)):
        ax.bar(np.arange(len(mat)),mat[:,i],color=[kind if x>=0 else '#97B7C9' for x in mat[:,i]],width=.58)
        ax.set_ylabel(f'{title} {unit}')
        ax.axhline(0,color='#819AA6',linewidth=.8)
        ax.grid(axis='y',alpha=.22)
        if i==2:
            ax.set_yticks([0,1])
    axs[-1].set_xticks(np.arange(len(mat)),names,rotation=17,ha='right')
    axs[-1].set_xlabel('后一窗沿用上一窗速率。其余用例从零速率开始。所有柱值与独立公式逐项相同。')
    fig.savefig(OUT/'fig_02_decoder_formula_check.png',dpi=160,bbox_inches='tight',pad_inches=.2)
    plt.close(fig)


def chain_figure():
    base=trace('pair1_minus_live')
    control=trace('pair1_minus_execution_zero')
    frames_live=frames(BUILD/'pair1_minus_live.gif')
    im,d=canvas((1510,676),'动作如何影响下一次神经输出','第一对 -19° 布局 · 第 2 和第 3 个控制 tic · 同样的初态及解码器')
    for x,i,title in ((34,1,'Tic 2 的输入'),(564,2,'Tic 3 的新画面')):
        label(d,(x,123),title,26,bold=True)
        im.paste(frames_live[i].resize((460,345)),(x,169))
    arrow(d,(501,330),(552,330))
    card(d,(1050,170,1474,317),'Tic 2 实际执行',[
        f'下行尖峰 {base[1]["spikes"]}',f'偏航 {base[1]["yaw_delta"]:+.2f}°　位移 {base[1]["move_delta"]:.2f}'])
    card(d,(1050,333,1474,514),'Tic 3 脑和动作',[
        f'正常尖峰 {base[2]["spikes"]}',f'屏蔽执行 {control[2]["spikes"]}',
        f'转向命令 {base[2]["predicted"][0]:.2f} 对 {control[2]["predicted"][0]:.2f}'])
    label(d,(36,544),f'复眼摘要 {base[1]["retina_sha256"][:12]}',22,MUTED)
    label(d,(566,544),f'复眼摘要 {base[2]["retina_sha256"][:12]}',22,MUTED)
    label(d,(36,613),'屏蔽执行组在 tic 2 仍算出同一命令。引擎收到零动作后，tic 3 仍保留原复眼输入。',22)
    im.save(OUT/'fig_03_tick_chain_example.png')


def timeseries():
    names=['pair1_minus_live','pair1_minus_execution_zero']
    runs=[trace(k) for k in names]
    fig,axs=plt.subplots(5,1,figsize=(11.4,8.9),sharex=True,layout='constrained')
    fig.suptitle('实时反馈改变下行放电与下一步动作命令',fontsize=19,x=.065,ha='left')
    t=np.arange(1,len(runs[0])+1)
    for seq,group,style in zip(runs,('正常：','屏蔽执行：'),('-','--'),strict=True):
        hz=np.asarray([row['smoothed_hz'] for row in seq])
        cmd=np.asarray([row['predicted'] for row in seq])
        axs[0].plot(t,hz[:,0],style,color=BLUE,label=group+'右')
        axs[0].plot(t,hz[:,1],style,color=GOLD,label=group+'左')
        axs[1].plot(t,hz[:,2]+hz[:,3],style,color=BLUE,label=group+'合计')
        axs[2].plot(t,cmd[:,0],style,color=BLUE,label=group+'转向')
        axs[2].plot(t,cmd[:,1],style,color=GOLD,label=group+'前进')
        axs[3].step(t,cmd[:,3],style,where='mid',color=BLUE if style=='-' else GOLD,label=group+'开火')
    with np.load(BINARY/'trials'/f'{names[0]}_retina.npz') as a, np.load(BINARY/'trials'/f'{names[1]}_retina.npz') as b:
        diff=np.sqrt(np.mean((a['intensity']-b['intensity'])**2,axis=1))
    axs[4].plot(t,diff,color=BLUE)
    units=['DNp20 (Hz)','DNpe017 (Hz)','命令幅度','开火键','复眼 RMS 差']
    for j,(ax,unit) in enumerate(zip(axs,units,strict=True)):
        ax.set_ylabel(unit)
        ax.grid(axis='y',alpha=.17)
        ax.axvline(3,color='#8296A0',linewidth=1)
        if j<4:
            ax.legend(frameon=False,ncol=4,loc='upper right',fontsize=8)
    axs[3].set_yticks([0,1])
    axs[4].set_xlabel('控制 tic　虚线位置为复眼输入首次分离。图中动作是读出计算值。')
    fig.savefig(OUT/'fig_04_neural_action_timeseries.png',dpi=145)
    plt.close(fig)


def history():
    root=OUT/'report_assets_history'
    diag=HERE.parent

    def slot(name,caption):
        target=root/name
        target.mkdir(parents=True,exist_ok=True)
        (target/'caption.txt').write_text(caption+'\n',encoding='utf-8')
        return target

    for name,scene,meaning in (('01_R7_tracking','moving','冻结视叶工程策略追踪并接近移动目标。'),
                               ('02_R7_obstacle','barrier','工程策略在代表布局里越过挡板并重新接近目标。')):
        dest=slot(name,f'证明范围：{meaning}\n适合：工程版可玩性展示。\n局限：单局代表性回放。读出使用视叶工程控制器。来源 /root/doom-r7/runs/demo_before_after/eval_step_10000/{scene}.gif。')
        shutil.copy2(BUILD/f'{scene}.gif',dest/f'{scene}.gif')
    dest=slot('03_R7_learning_curve','证明范围：保留的训练曲线展示验证表现随步数变化。\n适合：工程版训练结果页。\n局限：外部 PPO 读出训练。最终留出 39/60 在 0 与 10k 步相同。来源 TRAINING_RESULTS.md 与原始 assets/learning_curve.png。')
    shutil.copy2(diag/'2026-12-02-gameplay-r7'/'assets'/'learning_curve.png',dest/'learning_curve.png')
    dest=slot('04_R7_success_rates','证明范围：固定独立测试中，验证选择的真实视叶策略与匹配感光对照的成功数。\n适合：工程性能对照页。\n局限：一个种子、同一 60 局地图，未证明连接组训练优势。重绘 TOPOLOGY_CONTROLS.md，种子 71037。')
    fig,ax=plt.subplots(figsize=(7,3.3),layout='constrained')
    ax.bar(['视叶 0 步','视叶 10k 步','感光 10k 步'],[39,39,44],color=[BLUE,BLUE,'#90A8B7'])
    ax.set(ylim=(0,62),ylabel='成功局数 / 60',title='R7 独立留出测试')
    for i,val in enumerate((39,39,44)):
        ax.text(i,val+1,f'{val}/60',ha='center')
    fig.savefig(dest/'success_rates.png',dpi=165)
    plt.close(fig)
    dest=slot('05_R6_GPU','证明范围：同机同图模拟 100 ms 神经时间，CPU 1153.821 ms，CUDA CSR 2.347 ms，约 492 倍。\n适合：计算基础设施或加速页。\n局限：视叶核心积分，计时不包含游戏读出和端到端交互。重绘 GPU_BENCHMARK.md。')
    fig,ax=plt.subplots(figsize=(7,3.3),layout='constrained')
    values=[1153.821,4.735,2.347]
    ax.bar(['NumPy CPU','CUDA scatter','CUDA CSR'],values,color=['#90A8B7','#6399AD',BLUE])
    ax.set(yscale='log',ylim=(1,2800),ylabel='耗时 ms（对数轴）',title='视叶核心积分约 492 倍加速')
    for i,val in enumerate(values):
        ax.text(i,val*1.15,f'{val:.3f}',ha='center')
    fig.savefig(dest/'cpu_gpu_492x.png',dpi=165)
    plt.close(fig)
    dest=slot('06_R8_weights','证明范围：独立工程图的对齐奖励实验改变了 96 条真实解剖边的有效增益。\n适合：内部学习探索页。\n局限：工程派生图。三臂留出结果均为 3/4，完整生物图写回 0 条。由已记录的最后训练步增益重绘。')
    with np.load(BUILD/'aligned_training_static_03_learning.npz') as z:
        change=(z['local_eligibility_gain'][-1,2]-1)*100
    assert change.shape==(96,) and np.count_nonzero(change)==96
    fig,ax=plt.subplots(figsize=(8,3.3),layout='constrained')
    ax.bar(np.arange(1,97),change,color=[BLUE if x>0 else GOLD for x in change],width=.85)
    ax.axhline(0,color=MUTED,linewidth=.8)
    ax.set(xlabel='工程图可塑边序号',ylabel='增益变化 %',title='R8 的 96 条边有效增益变化')
    fig.savefig(dest/'gain_changes.png',dpi=165)
    plt.close(fig)
    for number,condition in (('07','before'),('08','aligned')):
        dest=slot(f'{number}_R8_{condition}',f'证明范围：R8 工程派生图的同类独立评估回放，条件为 {condition}。\n适合：学习前后回放页。\n局限：代表局。冻结和对齐奖励的最终成功率均为 3/4。来源 R8 engineering_fixed_inputs。')
        shutil.copy2(diag/'2026-12-03-intrinsic-r8'/'evidence'/'engineering_fixed_inputs'/condition/'evaluation'/'test_static_00.gif',dest/'demo.gif')
    dest=slot('09_R10_rhythm','证明范围：局部 MaleCNS 作者参考回路存在节律。\n适合：动力学旁证页。\n局限：局部、人工驱动，与冻结视觉到按键闭环的证据独立。来源 R10 author_motor_wave.gif。')
    shutil.copy2(diag/'2026-12-03-sensorimotor-r10'/'evidence'/'evidence_final'/'author_motor_wave.gif',dest/'author_motor_wave.gif')
    dest=slot('10_R12_feedback','证明范围：同一实测 DNg100 驱动，返回边连接把 4.29 Hz 提升到 10 Hz。\n适合：局部反馈机制页。\n局限：单源诊断。真实背景下接回仍为 3.30 Hz。由 R12 T76_verified/boundary.json 重绘。')
    z=json.loads((BUILD/'boundary.json').read_text())['expansion']
    names=['measured_none_feedback_open','measured_none_feedback_intact','measured_actual_feedback_intact']
    val=[z[k]['pooled_author_hz'] for k in names]
    fig,ax=plt.subplots(figsize=(7.3,3.55),layout='constrained')
    ax.axhspan(7,15,color='#E4F0F3',label='参考频段')
    ax.bar(['单源 · 断开','单源 · 接回','真实背景 · 接回'],val,color=['#8CA4B5',BLUE,GOLD])
    for i,v in enumerate(val):
        ax.text(i,v+.3,f'{v:.2f}',ha='center')
    ax.set(ylim=(0,15.5),ylabel='群体自相关频率 Hz',title='R12 局部反馈与运动节律')
    ax.legend(frameon=False,loc='upper left')
    fig.savefig(dest/'rhythm_feedback.png',dpi=165)
    plt.close(fig)


if __name__=='__main__':
    diagram()
    gifs()
    formula_figure()
    chain_figure()
    timeseries()
    history()

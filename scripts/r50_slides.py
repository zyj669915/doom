from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
import json
from pathlib import Path
d=Path('runs/r50')
for f,w in [('R',''),('B','bd')]:fm.registerFont(TTFont(f,'C:/Windows/Fonts/msyh'+w+'.ttc'))
c=canvas.Canvas('docs/DoomFly-R50.pdf',pagesize=(960,540))
c.setTitle('DoomFly | 果蝇连接组的目标换边响应')
ink='#112941';teal='#00796F';gray='#4D6376';orange='#B84B20';light='#E4EFEE';bg='#F8FAF8'
def rect(x,y,w,h,col):
 c.setFillColor(HexColor(col));c.rect(x,540-y-h,w,h,fill=1,stroke=0)
def txt(x,y,s,n=16,col=ink,b=0,width=880):
 f='B' if b else 'R';s=str(s)
 n=min(n,width*1.0/max(.1,fm.stringWidth(s,f,1)))
 c.setFillColor(HexColor(col));c.setFont(f,n);c.drawString(x,540-y,s)
def line(x,y,a,b,col='#CCD9DA',w=1):
 c.setStrokeColor(HexColor(col));c.setLineWidth(w);c.line(x,540-y,a,540-b)
def page(i,section,title,note):
 rect(0,0,960,540,bg);rect(0,0,12,540,teal)
 txt(43,33,'DOOMFLY    /    '+section,12,teal,1);txt(837,33,'R50    /    0'+str(i),12,gray,1)
 txt(42,80,title,29,ink,1);line(43,498,915,498);txt(43,520,note,11,gray)
def banner(y,s):
 rect(43,y,872,45,light);txt(58,y+29,s,16,teal,1,840)
def table(y,rows,widths,h=46):
 for i,row in enumerate(rows):
  if not i:rect(43,y,872,h,ink)
  elif i%2:rect(43,y,872,h,'#EAF1F2')
  x=43
  for j,(s,w) in enumerate(zip(row,widths)):
   txt(x+11,y+h*.65,s,15 if i else 14,'#FFFFFF' if not i else ink if j else teal,int(not i or not j),w-17);x+=w
  y+=h
def photo(i,x,y,w):
 c.drawImage(str(d/f'img{i}.png'),x,540-y-w*.75,width=w,height=w*.75)
page(1,'视觉定向实验     /     2026.12.24','同一怪物在左右两侧，脑网的转向信号有何不同？','原版 Freedoom 2 · 地图 15 · 同一只 Zombieman · 单帧独立重置 · R48 监督权重 · 转向值为无量纲读出')
txt(43,114,'同一镜头下的两张游戏原图。分别输入脑网，模型只能看到固定复眼采样的 RGB。',16,gray)
for j,(i,s) in enumerate([(18,'怪物在左    +0.618'),(19,'怪物在右    −0.447')]):
 x=43+j*302;photo(i,x,150,288);txt(x,398,s,18,teal,1)
txt(667,183,'12 / 12',45,teal,1);txt(668,211,'左图读出高于右图',17,ink,1)
txt(667,287,'0 / 12',45,orange,1);txt(668,315,'两侧都达到有效动作门槛',16,ink,1)
txt(668,361,'示例中两次方向均正确，',14,gray);txt(668,383,'幅度都低于 0.8。',14,gray)
banner(434,'小样本支持相对位置响应。原版地图上的敌人身份识别、独立对准和停稳仍未通过。')
c.showPage()
page(2,'证据边界','项目已经验证了哪些能力？','来源  docs/experiments.md  ·  runs/r34-final/audit.json  ·  runs/r38/presence.json  ·  runs/r48/done.json')
table(111,[['实验条件','观测结果','能说明什么'],['移动条纹','4 个运动条件转向均正确','视觉运动可以驱动转向'],['R34 自建灰房','40/40 闭环通过，末 5 步停稳','受控场景能对准，训练场景有重合'],['R38 原生关卡盲测','偏心图 120 张，有效 18，反向 27','原生场景迁移失败'],['R48 原生静态开发','96 张侧图，有效 5，反向 2','监督后多数画面没有起转'],['R50 固定镜头复核','12 对相对排序全对，双侧有效 0 对','位置变化可测，绝对动作仍不可靠']],[186,312,374],51)
txt(44,450,'全程区分原始画面与人工考场。R28–30 含外部模块，未计入内部连接训练成绩。',15,gray)
txt(44,477,'R34 的 1,280 次动作已用 RGB 独立复算，最大误差 2.65 × 10⁻⁸。灰房成绩不能推广到原生地图。',14,gray)
c.showPage()
page(3,'同镜头复核','12 对画面逐一比较，左图读出都更偏左','来源  runs/r50/scenes.json、compare.json  ·  左右位置只用于离线配对和评分  ·  红色虚线位置为 ±0.8 阈值')
txt(44,113,'R48 监督模型     ●  目标在左',14,teal,1);txt(266,113,'●  目标在右',14,orange,1)
ys=json.loads((d/'compare.json').read_text())['sup']['y'];sc=json.loads((d/'scenes.json').read_text())
X=lambda z:374+235*z
for v in [-.8,0,.8]:
 c.setDash(3,3);line(X(v),144,X(v),446,gray if v==0 else orange);c.setDash();txt(X(v)-10,139,str(v),12,gray)
for i,(a,b) in enumerate(ys):
 y=159+i*25;txt(43,y+4,'%02d   MAP%02d'%(i+1,sc[i]['m']),12,gray)
 line(X(b),y,X(a),y,'#829699',2)
 for v,col in [(b,orange),(a,teal)]:
  c.setFillColor(HexColor(col));c.circle(X(v),540-y,4.2,fill=1,stroke=0)
txt(659,159,'18 / 24',28,ink,1);txt(659,184,'单图方向符号正确',15,gray)
txt(659,232,'1 / 24',28,ink,1);txt(659,257,'达到正确动作门槛',15,gray)
for j,s in enumerate(['5 张地图，11 对 Zombieman','和 1 对 DoomImp。','8 对至少有一帧用于 R48 训练。','其余 4 对仍有地图或路线重合','的可能，不能作为独立盲测。']):txt(659,307+24*j,s,14,gray)
txt(43,475,'按相机位姿固定、无按键、同一实例换边筛选。11 对符合原大目标标准，另 1 对偏角小于 8°。',14,gray)
c.showPage()
page(4,'关键对照','全部恢复原始增益后，仍有 12 对排序正确','来源  runs/r50/holdout.json、compare.json  ·  5 折从原始增益起步，每折只调整 DNa02 的 1,130 条已有入边')
table(113,[['组别','排序 /12','符号 /24','有效 /24','反向 /24','双对 /12'],['原始增益，固定视觉与读出',12,12,12,12,0],['R37 已校准',12,16,6,0,0],['R48 监督',12,18,1,0,0],['按地图留出，真实标签',12,19,15,4,3],['按地图留出，打乱标签',12,18,15,4,3]],[290,115,115,115,115,122],45)
txt(43,411,'原始增益下 24 张图全部左转。目标在右时，左转幅度减小，仍然没有转向右边。',16,orange,1)
banner(435,'留图训练后有 3 对双侧有效，乱序也有 3 对。现有证据不足以把改善归因于正确监督。')
c.showPage()
page(5,'神经动力学','训练加重了转向抵消，但减少抵消仍不足以对准','来源  runs/r49/sup_probe.json、sup_cancel.json、frozen_cancel.json、done.json  ·  离线分析未接入动作读出')
txt(44,119,'中央群的方向排序最强，但多重校正后证据有限',17,ink,1)
table(142,[['离线读出位置','排对 /48'],['复眼 RGB','29'],['视觉投射','31'],['中央内在神经元','36'],['DNa02 入边来源','29'],['DNa02 左右差','30']],[244,116],39)
rect(411,142,505,234,bg)
txt(443,165,'四次输出合计保留的幅度',17,ink,1)
for i,(name,v) in enumerate([('R37 校准',83.4),('R48 监督',39.4),('R49 分时训练',78.4)]):
 y=194+i*56;txt(445,y+14,name,14,gray);rect(573,y,250,18,'#DEE6E7');rect(573,y,v*2.5,18,teal if i!=1 else orange);txt(840,y+15,str(v)+'%',14,ink,1)
txt(44,406,'中央群 36/48 的校正置换比例为 0.067。所测群体的平均饱和比例均低于 0.01%。',15,gray)
banner(437,'把保留幅度从 39% 提到 78% 后，双侧都转对的从 1/48 变为 0/48。仅提高动作幅度不够。')
c.showPage()
page(6,'奖励对照','模拟多巴胺提高了起转频率，也放大了单侧偏向','来源  runs/r48/table.md、reward.npz、follow_done.json  ·  三个种子共用画面  ·  模拟调制为算法假设')
table(111,[['R48 原生开发集','左有效 /48','右有效 /48','反向 /96','空场误转 /32','双对 /48'],['监督后冻结',3,2,2,1,1],['模拟奖励 4803',43,1,43,30,1],['模拟奖励 4811',35,2,37,28,2],['模拟奖励 4823',41,1,42,28,1]],[222,132,132,115,151,120],48)
txt(44,393,'同种子下，模拟多巴胺和直接奖惩在 160 张画面上分别只有 0、1、0 个离散动作不同。',16,ink,1)
txt(44,422,'每组只做一次匹配步长的微调，不能据此否定其他奖励协议。',15,gray)
banner(444,'先验证模型能否在新场景里把左右分开，再比较奖励机制对学习速度和稳定性的贡献。')
c.showPage()
page(7,'论文复核','八篇论文分别能支持哪一步？','页码按桌面 DoomFly论文 文件夹中的英文 PDF 顺序计。FlyGM 中文译本为同一论文，未重复计数。')
table(106,[['本地文件 / 页码','原论文的方法','在本项目中的用途'],['01  FlyGM   4–5','编码器、图更新与动作解码器','借鉴训练阶段，保留现有固定读出'],['02  Cho 等   1、12','固定拓扑，每条边学习标量','支持原边优化，任务为算术与语言'],['03  FLYNN   3–4','用 DAgger 收集策略偏离后的样本','闭环阶段离线补标，标签不接管动作'],['04  Vaxenburg 等   1、3','分层运动控制与视觉引导','分开验收转向和导航'],['05  Narvekar 等   9–12','课程生成、排序和迁移','报告迁移结果和全部采样成本'],['06  Minnick 等   9、26','气味与模拟多巴胺的配对对照','比较配对、非配对和冻结'],['07  BrainTrace   1、8','拟合静息神经活动','参考长时序学习的内存成本'],['08  Dhiman   1–3','检验初始化和拓扑对照的影响','匹配起点与预算，项目内不重连']],[246,294,332],39)
txt(44,479,'以上研究提供方法依据，各自的任务和可训练参数不同，不能替代本项目的原生游戏验收。',14,gray)
c.showPage()
page(8,'下一轮实验','先证明响应跟着目标走，再验证能否停稳','DoomFly  /  R50     原始 RGB  ·  固定复眼与运动读出  ·  仅训练已有突触的正增益  ·  无外部控制器')
for i,(a,b,e) in enumerate([('01','扩充同镜头自然换边','每局最多一对，按地图、物种、方向顺序和目标大小平衡，独立留出新场景。'),('02','加入非敌人和空场干扰','保留完整背景，分别测怪物、箱子、墙面和无目标画面。无真实友军时标明未测。'),('03','锁定模型后再验收','同时看双侧有效、反向大转、空场误转和居中误转。通过后才进入真实闭环。')]):
 y=151+i*104;txt(45,y,a,30,teal,1);txt(126,y-3,b,20,ink,1);txt(126,y+29,e,15,gray);line(44,y+54,915,y+54)
banner(437,'本批固定镜头中，目标换边与转向读出变化方向一致。识别敌人身份和自主索敌仍待验证。')
c.showPage();c.save()


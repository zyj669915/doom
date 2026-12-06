"""One-page summary for print and presentation."""
from reportlab.lib.colors import HexColor, white
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph

from evidence_data import OUT

pdfmetrics.registerFont(TTFont('YaHei','C:/Windows/Fonts/msyh.ttc',subfontIndex=0))
pdfmetrics.registerFont(TTFont('YaHeiBold','C:/Windows/Fonts/msyhbd.ttc',subfontIndex=0))
NAVY=HexColor('#173247')
BLUE=HexColor('#227899')
MUTED=HexColor('#496272')
PALE=HexColor('#E9F4F8')
AMBER=HexColor('#9B4C22')


def make():
    path=OUT/'00_EXECUTIVE_SUMMARY.pdf'
    c=canvas.Canvas(str(path),pagesize=A4)
    c.setTitle('完整 MaleCNS 实时闭环验收')
    c.setAuthor('MaleCNS × ViZDoom 验证记录')
    width,height=A4
    gutter=36

    def text(x, y, value, size=10, bold=False, ink=NAVY):
        c.setFillColor(ink)
        c.setFont('YaHeiBold' if bold else 'YaHei',size)
        c.drawString(x,y,value)

    def para(x,y,width_,value,size=9.4,leading=15,ink=NAVY,bold=False):
        style=ParagraphStyle('p',fontName='YaHeiBold' if bold else 'YaHei',fontSize=size,leading=leading,
                             wordWrap='CJK',alignment=TA_LEFT,textColor=ink,spaceAfter=0,spaceBefore=0)
        paragraph=Paragraph(value,style)
        _,h=paragraph.wrap(width_,height)
        paragraph.drawOn(c,x,y-h)
        return y-h

    c.setFillColor(BLUE)
    c.rect(0,height-9,width,9,fill=1,stroke=0)
    text(gutter,796,'完整 MaleCNS 实时闭环验收',23,True)
    text(gutter,770,'冻结 E2 CUDA FP64　·　Doomfly 71ecf53 四细胞固定读出',9.6,ink=MUTED)
    c.setFillColor(PALE)
    c.roundRect(gutter,668,523,76,8,fill=1,stroke=0)
    text(49,719,'SUPPORTED',16,True,AMBER)
    para(50,706,488,'四个配对布局均确认真实动作改变画面，后续放电和命令继续变化。两对镜像的实测偏航均未反向。',11,17,bold=True)

    for x,label,value in ((36,'真实反馈链','4 / 4 布局'),(215,'解码人工用例','9 / 9'),(394,'镜像方向','0 / 2 对')):
        text(x,644,label,9.3,ink=MUTED)
        text(x,621,value,16,True,BLUE if x<394 else AMBER)
    c.setStrokeColor(HexColor('#C5D9E2'))
    c.line(gutter,603,559,603)
    y=585
    details=[('闭环成立','原实验 12 局、360 tic。让解码器接收零尖峰后，实际动作归零。屏蔽执行时，脑照常积分，后续画面和下行活动与正常组分离。'),
             ('解码正确','四个 bodyId 为 10059、10162、10527、555871。上游源码类核对、人工尖峰公式及所有逐步动作日志通过。'),
             ('视觉反馈','补做 2 局、60 tic。固定首帧后，游戏画面仍变，复眼输入各只保留 1 种；尖峰和命令与屏蔽执行组逐窗相同。'),
             ('方向限制','对称目标未使 DNp20 的平滑速率差换符号。四局净偏航均为负，最早未达标点已定位到解码前的下行读出信号。'),
             ('接口含义','通用的是感觉—动作闭环原理。此固定 BCI 是工程映射，DNpe017 同时控制前进和开火，动作具有耦合。'),
             ('训练基线','结果可用于复现和工程训练前对照。游戏策略和完整图内部学习仍待独立验证，本轮权重保持冻结。')]
    for title,body in details:
        text(gutter,y-11,title,10,True)
        y=para(125,y,428,body)-13

    c.setStrokeColor(HexColor('#C5D9E2'))
    c.line(gutter,286,559,286)
    text(gutter,268,'建议展示的五项证据',11,True)
    for i,(label,name) in enumerate([
        ('关键相邻两步','fig_03_tick_chain_example.png'),('有执行与无执行','gif_02_execution_ablation_comparison.gif'),
        ('镜像方向未过','gif_04_left_right_mirror.gif'),('人工尖峰核对','fig_02_decoder_formula_check.png'),
        ('完整 30 tic','fig_04_neural_action_timeseries.png')]):
        text(gutter,246-i*21,label,9,bold=True)
        text(133,246-i*21,name,9,ink=MUTED)
    c.setFillColor(PALE)
    c.roundRect(gutter,67,523,54,8,fill=1,stroke=0)
    para(49,106,498,'一句话结论　完整脑已经能通过原版读出行动并接受反馈，左右镜像转向仍存在固定方向偏置。',11,16,bold=True)
    text(gutter,39,'基线 5500b99　·　4 个布局　·　420 个已核验控制 tic',8,ink=MUTED)
    c.showPage()
    c.save()


if __name__=='__main__':
    make()

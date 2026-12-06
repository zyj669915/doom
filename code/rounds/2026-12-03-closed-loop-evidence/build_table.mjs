import fs from 'node:fs/promises';
import path from 'node:path';
import { SpreadsheetFile, Workbook } from '@oai/artifact-tool';

const root = process.argv[2];
const rows = JSON.parse(await fs.readFile(path.join(root, '.build', 'sheet_rows.json'), 'utf8'));
const workbook = Workbook.create();
const sheet = workbook.worksheets.add('闭环结果');
const height = rows.length + 5;
const family = 'Microsoft YaHei';
const main = sheet.getRange(`B2:L${height}`);
sheet.showGridLines = false;
main.format.font = {name:family,size:10,color:'#233B50'};
main.format.verticalAlignment='center';
sheet.getRange('A:A').format.columnWidth=2.5546875;
sheet.getRange('B2').values=[['冻结 MaleCNS 闭环验收结果']];
sheet.getRange('B2').format.font={name:family,size:14,bold:true,color:'#233B50'};
sheet.getRange('B2:L2').format.borders={bottom:{style:'thin',color:'#A4BAC7'}};
sheet.getRange('B3').values=[['闭环结果']];
sheet.getRange('B5').values=[['闭环物理链 4/4　镜像方向 0/2　总评 SUPPORTED']];
sheet.getRange('A6').values=[['x']];
sheet.getRange('A6').format.font={name:family,size:10,color:'#A4BAC7'};
sheet.getRange(`B6:L${height}`).values=rows;
sheet.getRange(`B6:L${height}`).format.rowHeight=14;
sheet.getRange('B6:L6').format.fill='#F2F2F2';
sheet.getRange('B6:L6').format.font={name:family,size:10,bold:true,color:'#233B50'};
sheet.getRange('B6:L6').format.horizontalAlignment='center';
sheet.getRange(`D7:I${height}`).format.horizontalAlignment='right';
sheet.getRange(`D7:H${height}`).setNumberFormat('0');
sheet.getRange(`I7:I${height}`).setNumberFormat('0.00');
const widths=[18,18,12,13,13,14,13,14,19,15,17];
for (const [i,width] of widths.entries()) {
  const col=String.fromCharCode(66+i);
  sheet.getRange(`${col}6:${col}${height}`).format.columnWidth=width;
}
for(let i=0;i<rows.length-1;i++) {
  if(rows[i+1][1]==='正常闭环') sheet.getRange(`B${7+i}:L${7+i}`).format.fill='#E9F1F6';
}
sheet.getRange(`B${height+2}`).values=[['数据来源 raw_logs 中逐局 CSV。动作栏为引擎记录。']];
sheet.getRange(`B${height+2}`).format.font={name:family,size:10,italic:true,color:'#233B50'};
workbook.recalculate();
const png=await workbook.render({sheetName:'闭环结果',range:`A1:L${height+2}`,scale:1,format:'png'});
await fs.writeFile(path.join(root,'.build','table_preview.png'),new Uint8Array(await png.arrayBuffer()));
await (await SpreadsheetFile.exportXlsx(workbook)).save(path.join(root,'report','table_01_validation_summary.xlsx'));

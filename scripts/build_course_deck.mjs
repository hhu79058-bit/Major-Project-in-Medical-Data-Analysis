import fs from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { Presentation, PresentationFile } from "@oai/artifact-tool";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = process.env.CTG_REPO_ROOT
  ? path.resolve(process.env.CTG_REPO_ROOT)
  : path.resolve(__dirname, "..");
const finalPptx = process.env.CTG_FINAL_PPTX
  ? path.resolve(process.env.CTG_FINAL_PPTX)
  : path.join(repoRoot, "deliverables", "医学数据分析课程设计答辩PPT_初稿.pptx");
const qaDir = process.env.CTG_QA_DIR
  ? path.resolve(process.env.CTG_QA_DIR)
  : path.join(repoRoot, "deliverables", "ppt_qa");

const colors = {
  canvas: "#FFFFFF",
  ink: "#111111",
  muted: "#555555",
  panel: "#EDEDED",
  rule: "#B8BCC4",
  accent: "#000000",
};

const figures = {
  classDistribution: path.join(repoRoot, "outputs", "figures", "class_distribution.png"),
  boxplots: path.join(repoRoot, "outputs", "figures", "top_feature_boxplots.png"),
  modelComparison: path.join(repoRoot, "outputs", "figures", "model_comparison.png"),
  confusionMatrix: path.join(repoRoot, "outputs", "figures", "confusion_matrix.png"),
  importance: path.join(repoRoot, "outputs", "figures", "permutation_importance.png"),
};

function contentFrame() {
  return { left: 42, top: 36, width: 1196, height: 648 };
}

function slideTitle(slide, title, label = "CTG 课程设计") {
  const labelBox = slide.shapes.add({
    geometry: "textbox",
    position: { left: 42, top: 36, width: 300, height: 28 },
    fill: "none",
    line: { style: "solid", fill: "none", width: 0 },
  });
  labelBox.text = label;
  labelBox.text.style = { fontSize: 16, bold: false, color: colors.muted };

  const titleBox = slide.shapes.add({
    geometry: "textbox",
    position: { left: 42, top: 76, width: 930, height: 62 },
    fill: "none",
    line: { style: "solid", fill: "none", width: 0 },
  });
  titleBox.text = title;
  titleBox.text.style = { fontSize: 42, bold: true, color: colors.ink };
}

function addPageNumber(slide, page) {
  const pageBox = slide.shapes.add({
    geometry: "textbox",
    position: { left: 1168, top: 660, width: 70, height: 20 },
    fill: "none",
    line: { style: "solid", fill: "none", width: 0 },
  });
  pageBox.text = String(page);
  pageBox.text.style = { fontSize: 14, color: colors.muted, alignment: "right" };
}

function addText(slide, { left, top, width, height, text, fontSize = 20, bold = false, color = colors.ink, alignment = "left" }) {
  const box = slide.shapes.add({
    geometry: "textbox",
    position: { left, top, width, height },
    fill: "none",
    line: { style: "solid", fill: "none", width: 0 },
  });
  box.text = text;
  box.text.style = { fontSize, bold, color, alignment };
  return box;
}

function addPanel(slide, { left, top, width, height, fill = colors.panel, lineFill = "none", lineWidth = 0, geometry = "rect" }) {
  return slide.shapes.add({
    geometry,
    position: { left, top, width, height },
    fill,
    line: { style: "solid", fill: lineFill, width: lineWidth },
  });
}

function addMetricCard(
  slide,
  { left, top, width, height, value, label, valueSize = 34, labelSize = 18, labelHeight = 48 },
) {
  addPanel(slide, { left, top, width, height, fill: colors.panel });
  addText(slide, {
    left: left + 26,
    top: top + 24,
    width: width - 52,
    height: 52,
    text: value,
    fontSize: valueSize,
    bold: true,
  });
  addText(slide, {
    left: left + 26,
    top: top + height - labelHeight - 26,
    width: width - 52,
    height: labelHeight,
    text: label,
    fontSize: labelSize,
    color: colors.muted,
  });
}

async function readImageBlob(imagePath) {
  const bytes = await fs.readFile(imagePath);
  return bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength);
}

async function addImage(slide, imagePath, { left, top, width, height }) {
  const blob = await readImageBlob(imagePath);
  slide.images.add({
    blob,
    contentType: "image/png",
    alt: path.basename(imagePath),
    fit: "contain",
    position: { left, top, width, height },
  });
}

function addThreeColumnSummary(slide, items) {
  const top = 308;
  const width = 340;
  const gap = 36;
  items.forEach((item, index) => {
    const left = 42 + index * (width + gap);
    addPanel(slide, { left, top, width, height: 230, fill: colors.panel });
    addPanel(slide, { left: left + 22, top: top + 24, width: 18, height: 18, fill: colors.accent });
    addText(slide, {
      left: left + 22,
      top: top + 58,
      width: width - 44,
      height: 36,
      text: item.title,
      fontSize: 24,
      bold: false,
    });
    addText(slide, {
      left: left + 22,
      top: top + 104,
      width: width - 44,
      height: 104,
      text: item.body,
      fontSize: 18,
      color: colors.ink,
    });
  });
}

async function buildDeck() {
  await fs.mkdir(path.dirname(finalPptx), { recursive: true });
  await fs.mkdir(qaDir, { recursive: true });

  const presentation = Presentation.create({
    slideSize: { width: 1280, height: 720 },
  });

  const slide1 = presentation.slides.add();
  slide1.background.fill = colors.canvas;
  addPanel(slide1, { left: 986, top: 0, width: 294, height: 720, fill: colors.panel });
  addText(slide1, {
    left: 42,
    top: 40,
    width: 220,
    height: 28,
    text: "医学数据分析课程设计答辩",
    fontSize: 16,
    color: colors.muted,
  });
  addText(slide1, {
    left: 42,
    top: 96,
    width: 860,
    height: 140,
    text: "基于机器学习的胎儿健康状态分类与影响因素分析",
    fontSize: 50,
    bold: true,
  });
  addText(slide1, {
    left: 42,
    top: 258,
    width: 760,
    height: 68,
    text: "数据集：UCI Cardiotocography\n任务：NSP 三分类建模、统计检验与结果解释",
    fontSize: 24,
    color: colors.muted,
  });
  addText(slide1, {
    left: 42,
    top: 560,
    width: 520,
    height: 78,
    text: "课程：医学数据分析\n日期：2026-06-25",
    fontSize: 22,
  });
  addText(slide1, {
    left: 1020,
    top: 564,
    width: 210,
    height: 60,
    text: "CTG\nCourse Deck",
    fontSize: 26,
    bold: true,
    alignment: "right",
  });
  addPageNumber(slide1, 1);

  const slide2 = presentation.slides.add();
  slide2.background.fill = colors.canvas;
  slideTitle(slide2, "研究背景与问题");
  addText(slide2, {
    left: 42,
    top: 156,
    width: 860,
    height: 102,
    text: "CTG 用于记录胎心率与宫缩变化，是产科监护中的常见数据来源。本项目关注课程层面的两个问题：哪些特征在三类胎儿状态之间存在稳定差异，以及哪类传统机器学习模型更适合完成三分类任务。",
    fontSize: 22,
  });
  addThreeColumnSummary(slide2, [
    {
      title: "临床场景",
      body: "CTG 能帮助识别正常、可疑与病理状态，但人工判读存在主观差异。",
    },
    {
      title: "研究问题",
      body: "比较统计差异、建模性能与解释结果，而不是只报一个准确率。",
    },
    {
      title: "结果边界",
      body: "课程项目仅反映数据集内关联，不直接用于临床诊断和治疗决策。",
    },
  ]);
  addPageNumber(slide2, 2);

  const slide3 = presentation.slides.add();
  slide3.background.fill = colors.canvas;
  slideTitle(slide3, "数据来源与变量定义");
  addText(slide3, {
    left: 42,
    top: 164,
    width: 560,
    height: 238,
    text: "数据来源：UCI Cardiotocography 公共数据集\n样本量：2126 条记录\n输入变量：21 个 CTG 衍生特征\n目标变量：NSP，分为正常、可疑、病理三类\n数据处理：排除 CLASS，避免把已编码类别信息泄漏到模型中",
    fontSize: 22,
  });
  addPanel(slide3, { left: 678, top: 164, width: 518, height: 380, fill: colors.panel });
  addMetricCard(slide3, { left: 706, top: 194, width: 142, height: 154, value: "2126", label: "有效样本" });
  addMetricCard(slide3, { left: 866, top: 194, width: 142, height: 154, value: "21", label: "输入特征" });
  addMetricCard(slide3, { left: 1026, top: 194, width: 142, height: 154, value: "3", label: "目标类别" });
  addText(slide3, {
    left: 706,
    top: 386,
    width: 462,
    height: 122,
    text: "类别标签：\n正常 normal：1655\n可疑 suspect：295\n病理 pathologic：176",
    fontSize: 22,
  });
  addText(slide3, {
    left: 678,
    top: 580,
    width: 518,
    height: 54,
    text: "重点控制目标泄漏、类别不平衡与重复记录带来的解释偏差。",
    fontSize: 18,
    color: colors.muted,
  });
  addPageNumber(slide3, 3);

  const slide4 = presentation.slides.add();
  slide4.background.fill = colors.canvas;
  slideTitle(slide4, "数据质量与类别分布");
  addPanel(slide4, { left: 42, top: 134, width: 690, height: 510, fill: colors.panel });
  await addImage(slide4, figures.classDistribution, { left: 70, top: 158, width: 634, height: 462 });
  addText(slide4, {
    left: 776,
    top: 174,
    width: 422,
    height: 176,
    text: "无缺失值，说明基础清洗成本较低。\n发现 12 条完全重复记录，保留原始数据以便与公开研究保持可比。\n类别分布明显偏向正常类，后续评估不能只看总体准确率。",
    fontSize: 22,
  });
  addMetricCard(slide4, { left: 776, top: 390, width: 196, height: 154, value: "0", label: "缺失值" });
  addMetricCard(slide4, { left: 994, top: 390, width: 196, height: 154, value: "12", label: "重复记录" });
  addText(slide4, {
    left: 776,
    top: 574,
    width: 420,
    height: 46,
    text: "分布特点决定了平衡准确率和 Macro-F1 更能反映模型真实表现。",
    fontSize: 18,
    color: colors.muted,
  });
  addPageNumber(slide4, 4);

  const slide5 = presentation.slides.add();
  slide5.background.fill = colors.canvas;
  slideTitle(slide5, "分析技术路线");
  const workflow = [
    "01 数据核验\n检查字段、缺失值与重复记录",
    "02 描述统计\n按 NSP 分组汇总分布特征",
    "03 单因素检验\nFDR 校正后识别显著变量",
    "04 回归筛选\n处理完全共线性与高 VIF",
    "05 模型比较\n五折交叉验证五类模型",
    "06 独立评估\n测试集与置换重要性解释",
  ];
  workflow.forEach((item, index) => {
    const row = Math.floor(index / 3);
    const col = index % 3;
    const left = 42 + col * 394;
    const top = 184 + row * 212;
    addPanel(slide5, { left, top, width: 356, height: 158, fill: colors.panel });
    addText(slide5, {
      left: left + 24,
      top: top + 26,
      width: 308,
      height: 106,
      text: item,
      fontSize: 24,
    });
  });
  addText(slide5, {
    left: 42,
    top: 618,
    width: 980,
    height: 34,
    text: "技术重点是把统计分析、模型选择和可解释性放进同一条分析链，而不是分别孤立展示。",
    fontSize: 18,
    color: colors.muted,
  });
  addPageNumber(slide5, 5);

  const slide6 = presentation.slides.add();
  slide6.background.fill = colors.canvas;
  slideTitle(slide6, "单因素与多因素分析");
  addPanel(slide6, { left: 42, top: 136, width: 694, height: 506, fill: colors.panel });
  await addImage(slide6, figures.boxplots, { left: 62, top: 160, width: 654, height: 458 });
  addText(slide6, {
    left: 778,
    top: 164,
    width: 420,
    height: 226,
    text: "单因素效应量前列变量为 DP、ASTV、ALTV、AC、MSTV，且 FDR 校正后仍保持显著。\n多项逻辑回归前移除了 Width、Min、Max 等完全共线变量，保留 DP、ASTV、ALTV、AC、MSTV、Mode、LB、Variance、UC 进入模型。",
    fontSize: 21,
  });
  addPanel(slide6, { left: 778, top: 422, width: 420, height: 140, fill: colors.panel });
  addText(slide6, {
    left: 804,
    top: 448,
    width: 372,
    height: 92,
    text: "结论：统计差异最明显的变量，后续在机器学习模型中也大多保持较高贡献度。",
    fontSize: 22,
  });
  addPageNumber(slide6, 6);

  const slide7 = presentation.slides.add();
  slide7.background.fill = colors.canvas;
  slideTitle(slide7, "模型比较");
  addPanel(slide7, { left: 42, top: 136, width: 694, height: 506, fill: colors.panel });
  await addImage(slide7, figures.modelComparison, { left: 62, top: 160, width: 654, height: 458 });
  addText(slide7, {
    left: 778,
    top: 164,
    width: 420,
    height: 170,
    text: "比较逻辑回归、支持向量机、K 近邻、随机森林与梯度提升，并同时考察未加权和类别加权方案。\n五折交叉验证中，梯度提升未加权方案的 Macro-F1 均值达到 0.905，综合表现最佳。",
    fontSize: 21,
  });
  addPanel(slide7, { left: 914, top: 420, width: 6, height: 120, fill: colors.panel });
  addPanel(slide7, { left: 1058, top: 420, width: 6, height: 120, fill: colors.panel });
  addText(slide7, {
    left: 778,
    top: 420,
    width: 120,
    height: 48,
    text: "0.905",
    fontSize: 30,
    bold: true,
  });
  addText(slide7, {
    left: 778,
    top: 476,
    width: 120,
    height: 62,
    text: "GB\nMacro-F1",
    fontSize: 16,
    color: colors.muted,
  });
  addText(slide7, {
    left: 942,
    top: 420,
    width: 98,
    height: 48,
    text: "0.892",
    fontSize: 30,
    bold: true,
  });
  addText(slide7, {
    left: 942,
    top: 476,
    width: 112,
    height: 62,
    text: "RF\nbalanced",
    fontSize: 16,
    color: colors.muted,
  });
  addText(slide7, {
    left: 1082,
    top: 420,
    width: 98,
    height: 48,
    text: "0.887",
    fontSize: 28,
    bold: true,
  });
  addText(slide7, {
    left: 1082,
    top: 476,
    width: 98,
    height: 62,
    text: "RF\nbase",
    fontSize: 16,
    color: colors.muted,
  });
  addText(slide7, {
    left: 778,
    top: 574,
    width: 420,
    height: 48,
    text: "类别加权并非总能提升结果，说明本数据集更适合先用模型结构区分边界。",
    fontSize: 18,
    color: colors.muted,
  });
  addPageNumber(slide7, 7);

  const slide8 = presentation.slides.add();
  slide8.background.fill = colors.canvas;
  slideTitle(slide8, "最终模型结果");
  addPanel(slide8, { left: 42, top: 136, width: 580, height: 546, fill: colors.panel });
  await addImage(slide8, figures.confusionMatrix, { left: 68, top: 160, width: 528, height: 498 });
  addText(slide8, {
    left: 662,
    top: 164,
    width: 536,
    height: 92,
    text: "最终模型为梯度提升。测试集整体准确率高，但更重要的是它在三类上保持了较均衡的识别能力。",
    fontSize: 22,
  });
  addMetricCard(slide8, { left: 662, top: 296, width: 250, height: 138, value: "0.951", label: "准确率 accuracy" });
  addMetricCard(slide8, { left: 948, top: 296, width: 250, height: 138, value: "0.888", label: "平衡准确率" });
  addMetricCard(slide8, { left: 662, top: 458, width: 250, height: 138, value: "0.915", label: "Macro-F1" });
  addMetricCard(slide8, { left: 948, top: 458, width: 250, height: 138, value: "0.984", label: "Macro-AUC OvR" });
  addText(slide8, {
    left: 662,
    top: 624,
    width: 536,
    height: 28,
    text: "可疑类召回率为 0.763，是当前最需要继续优化的薄弱环节。",
    fontSize: 18,
    color: colors.muted,
  });
  addPageNumber(slide8, 8);

  const slide9 = presentation.slides.add();
  slide9.background.fill = colors.canvas;
  slideTitle(slide9, "模型解释与局限性");
  addPanel(slide9, { left: 42, top: 136, width: 580, height: 506, fill: colors.panel });
  await addImage(slide9, figures.importance, { left: 68, top: 160, width: 528, height: 458 });
  addPanel(slide9, { left: 662, top: 164, width: 256, height: 220, fill: colors.panel });
  addPanel(slide9, { left: 942, top: 164, width: 256, height: 220, fill: colors.panel });
  addText(slide9, {
    left: 686,
    top: 188,
    width: 208,
    height: 156,
    text: "前五重要特征\nALTV\nASTV\nMean\nAC\nMSTV",
    fontSize: 24,
  });
  addText(slide9, {
    left: 966,
    top: 188,
    width: 208,
    height: 156,
    text: "解释边界\n重要性反映预测贡献\n不代表因果关系\n不能替代临床判断",
    fontSize: 24,
  });
  addText(slide9, {
    left: 662,
    top: 424,
    width: 536,
    height: 176,
    text: "主要局限：\n1. 数据类别不平衡，可疑类样本偏少。\n2. 存在重复记录，尚未做系统去重敏感性分析。\n3. 没有外部验证集，结果只能说明当前公开数据集上的表现。",
    fontSize: 22,
  });
  addPageNumber(slide9, 9);

  const slide10 = presentation.slides.add();
  slide10.background.fill = colors.canvas;
  slideTitle(slide10, "结论与下一步");
  addThreeColumnSummary(slide10, [
    {
      title: "核心结论",
      body: "梯度提升是本数据集上的最优模型，统计差异明显的 CTG 特征同时具备预测价值。",
    },
    {
      title: "当前不足",
      body: "可疑类召回率仍偏低，且项目缺少外部验证与去重敏感性分析。",
    },
    {
      title: "后续优化",
      body: "补充重采样策略、阈值优化和外部数据验证，进一步提高模型稳健性。",
    },
  ]);
  addText(slide10, {
    left: 42,
    top: 164,
    width: 980,
    height: 88,
    text: "这份课程设计完成了从数据核验、统计检验到模型评估和解释的完整流程，能够支撑一次完整答辩展示。",
    fontSize: 24,
  });
  addText(slide10, {
    left: 42,
    top: 620,
    width: 460,
    height: 30,
    text: "谢谢老师，欢迎提问。",
    fontSize: 24,
    bold: true,
  });
  addPageNumber(slide10, 10);

  for (const [index, slide] of presentation.slides.items.entries()) {
    const png = await presentation.export({ slide, format: "png", scale: 1 });
    const outPath = path.join(qaDir, `slide-${String(index + 1).padStart(2, "0")}.png`);
    await fs.writeFile(outPath, new Uint8Array(await png.arrayBuffer()));
  }

  const montage = await presentation.export({ format: "webp", montage: true, scale: 1 });
  await fs.writeFile(path.join(qaDir, "deck-montage.webp"), new Uint8Array(await montage.arrayBuffer()));

  const pptx = await PresentationFile.exportPptx(presentation);
  await pptx.save(finalPptx);
}

buildDeck().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});

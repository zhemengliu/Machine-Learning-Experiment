"""
生成实验七报告 - 前馈神经网络分类实验
"""

from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn

def add_heading(doc, text, level):
    """添加标题"""
    heading = doc.add_heading(text, level=level)
    for run in heading.runs:
        run.font.name = '宋体'
        run._element.rPr.rFonts.set(qn('w:eastAsia'), '宋体')
        if level == 0:
            run.font.size = Pt(16)
            run.font.bold = True
        elif level == 1:
            run.font.size = Pt(14)
            run.font.bold = True
        else:
            run.font.size = Pt(12)
            run.font.bold = True
    return heading

def add_paragraph(doc, text, font_size=11, bold=False, align=WD_ALIGN_PARAGRAPH.LEFT):
    """添加段落"""
    p = doc.add_paragraph()
    run = p.add_run(text)
    run.font.name = '宋体'
    run._element.rPr.rFonts.set(qn('w:eastAsia'), '宋体')
    run.font.size = Pt(font_size)
    run.font.bold = bold
    p.alignment = align
    return p

def add_table(doc, data, headers=None):
    """添加表格"""
    rows = len(data)
    cols = len(data[0]) if rows > 0 else 0
    
    table = doc.add_table(rows=rows + (1 if headers else 0), cols=cols)
    table.style = 'Table Grid'
    
    for i, row in enumerate(table.rows):
        for j, cell in enumerate(row.cells):
            cell.width = Cm(5)
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            if headers and i == 0:
                text = headers[j]
                run = p.add_run(text)
                run.font.bold = True
            else:
                text = data[i - 1][j] if headers else data[i][j]
                run = p.add_run(text)
            run.font.name = '宋体'
            run._element.rPr.rFonts.set(qn('w:eastAsia'), '宋体')
            run.font.size = Pt(10)
    
    return table

def add_code_block(doc, code):
    """添加代码块"""
    p = doc.add_paragraph()
    run = p.add_run(code)
    run.font.name = 'Consolas'
    run.font.size = Pt(10)
    p.paragraph_format.left_indent = Cm(1)
    return p

def create_report():
    """创建实验报告"""
    doc = Document()
    
    section = doc.sections[0]
    section.page_width = Cm(21)
    section.page_height = Cm(29.7)
    section.top_margin = Cm(2.54)
    section.bottom_margin = Cm(2.54)
    section.left_margin = Cm(3.17)
    section.right_margin = Cm(3.17)
    
    add_heading(doc, '实验七：前馈神经网络分类实验', level=0)
    
    add_paragraph(doc, '实验日期：2026年6月12日', font_size=11)
    add_paragraph(doc, '实验者：本科生机器学习实验课学生', font_size=11)
    doc.add_paragraph()
    
    # 一、实验目的
    add_heading(doc, '一、实验目的', level=1)
    objectives = [
        '1. 理解前馈神经网络的基本结构和原理',
        '2. 掌握反向传播算法（BP算法）的实现',
        '3. 使用PyTorch框架实现前馈神经网络',
        '4. 在Iris数据集上进行分类实验并分析结果'
    ]
    for obj in objectives:
        add_paragraph(doc, obj, font_size=11)
    doc.add_paragraph()
    
    # 二、实验原理
    add_heading(doc, '二、实验原理', level=1)
    
    add_heading(doc, '2.1 前馈神经网络结构', level=2)
    add_paragraph(doc, '前馈神经网络（Feedforward Neural Network, FNN）是一种多层神经网络，信息从输入层经过隐藏层逐层向前传播到输出层，没有反馈连接。', font_size=11)
    add_paragraph(doc, '网络结构包括：', font_size=11)
    add_paragraph(doc, '（1）输入层：接收原始数据特征，Iris数据集有4个特征，因此输入层有4个神经元。', font_size=11)
    add_paragraph(doc, '（2）隐藏层：位于输入层和输出层之间，用于提取数据特征。本实验使用1个隐藏层，包含64个神经元。', font_size=11)
    add_paragraph(doc, '（3）输出层：输出分类结果，Iris数据集有3个类别，因此输出层有3个神经元。', font_size=11)
    
    add_heading(doc, '2.2 激活函数', level=2)
    add_paragraph(doc, '激活函数为神经网络引入非线性，使网络能够学习复杂的非线性关系。本实验使用ReLU激活函数：', font_size=11)
    add_paragraph(doc, 'ReLU(x) = max(0, x)', font_size=11)
    add_paragraph(doc, 'ReLU函数在x大于0时输出x，在x小于等于0时输出0，计算简单且能有效缓解梯度消失问题。', font_size=11)
    
    add_heading(doc, '2.3 损失函数', level=2)
    add_paragraph(doc, '本实验使用交叉熵损失函数（Cross Entropy Loss），用于多分类问题：', font_size=11)
    add_paragraph(doc, 'L = -sum(y_i * log(y_hat_i))', font_size=11)
    add_paragraph(doc, '其中y_i是真实标签的one-hot编码，y_hat_i是模型预测的概率。', font_size=11)
    
    add_heading(doc, '2.4 反向传播算法（BP算法）', level=2)
    add_paragraph(doc, '反向传播算法是训练神经网络的核心算法，通过链式法则从输出层向输入层反向传播误差，更新网络参数。', font_size=11)
    add_paragraph(doc, '算法步骤：', font_size=11)
    add_paragraph(doc, '（1）前向传播：计算各层的输出和损失值。', font_size=11)
    add_paragraph(doc, '（2）反向传播：计算损失对各层参数的梯度。', font_size=11)
    add_paragraph(doc, '（3）参数更新：使用梯度下降法更新权重和偏置。', font_size=11)
    
    add_heading(doc, '2.5 优化器', level=2)
    add_paragraph(doc, '本实验使用Adam优化器，它结合了动量法和自适应学习率，自动调整每个参数的学习率，收敛速度快。', font_size=11)
    
    add_heading(doc, '2.6 正则化方法', level=2)
    add_paragraph(doc, '为防止过拟合，本实验使用以下正则化方法：', font_size=11)
    add_paragraph(doc, '（1）Dropout：随机丢弃部分神经元，减少神经元之间的依赖。', font_size=11)
    add_paragraph(doc, '（2）Batch Normalization：对每个批次的数据进行归一化，加速训练收敛。', font_size=11)
    doc.add_paragraph()
    
    # 三、实验数据集
    add_heading(doc, '三、实验数据集', level=1)
    
    add_heading(doc, '3.1 数据集介绍', level=2)
    add_paragraph(doc, '本实验使用Iris数据集，包含150个样本，分为3个类别：', font_size=11)
    add_paragraph(doc, '（1）Iris Setosa（山鸢尾）：50个样本', font_size=11)
    add_paragraph(doc, '（2）Iris Versicolor（变色鸢尾）：50个样本', font_size=11)
    add_paragraph(doc, '（3）Iris Virginica（维吉尼亚鸢尾）：50个样本', font_size=11)
    
    add_heading(doc, '3.2 特征描述', level=2)
    features = [
        ['特征名称', '含义'],
        ['Sepal Length', '花萼长度（cm）'],
        ['Sepal Width', '花萼宽度（cm）'],
        ['Petal Length', '花瓣长度（cm）'],
        ['Petal Width', '花瓣宽度（cm）']
    ]
    add_table(doc, features[1:], features[0])
    doc.add_paragraph()
    
    # 四、实验步骤
    add_heading(doc, '四、实验步骤', level=1)
    
    add_heading(doc, '4.1 算法流程图', level=2)
    flow_chart = """
开始
  |
  v
加载Iris数据集
  |
  v
数据预处理
  |--- 标准化数据 (StandardScaler)
  |--- 划分训练集和测试集 (80%/20%)
  |--- 转换为PyTorch Tensor
  |
  v
构建前馈神经网络
  |--- 输入层 (4) -> 隐藏层 (64) -> 输出层 (3)
  |--- 激活函数: ReLU
  |--- 正则化: BatchNorm + Dropout
  |
  v
训练神经网络
  |--- FOR epoch in 1..100:
  |     FOR batch in mini-batches:
  |       前向传播: 计算输出和损失
  |       反向传播: 计算梯度
  |       参数更新: Adam优化器
  |     END FOR
  |--- END FOR
  |
  v
模型评估
  |--- 计算测试集准确率
  |
  v
结束
    """
    add_code_block(doc, flow_chart)
    
    add_heading(doc, '4.2 实验参数设置', level=2)
    params = [
        ['参数', '值', '说明'],
        ['输入层大小', '4', 'Iris数据集特征数'],
        ['隐藏层大小', '64', '隐藏层神经元数'],
        ['输出层大小', '3', 'Iris数据集类别数'],
        ['学习率', '0.001', 'Adam优化器学习率'],
        ['训练轮数', '100', 'epoch数'],
        ['批次大小', '32', 'mini-batch大小'],
        ['Dropout率', '0.3', '随机丢弃概率']
    ]
    add_table(doc, params[1:], params[0])
    doc.add_paragraph()
    
    # 五、实验结果与分析
    add_heading(doc, '五、实验结果与分析', level=1)
    
    add_heading(doc, '5.1 训练过程', level=2)
    add_paragraph(doc, '训练过程中损失值变化如下：', font_size=11)
    training_data = [
        ['训练轮数', '损失值'],
        ['20', '0.3058'],
        ['40', '0.2269'],
        ['60', '0.1246'],
        ['80', '0.1377'],
        ['100', '0.1709']
    ]
    add_table(doc, training_data[1:], training_data[0])
    add_paragraph(doc, '分析：损失值在训练初期下降较快，后期趋于稳定，说明模型逐渐收敛。', font_size=11)
    
    add_heading(doc, '5.2 测试结果', level=2)
    add_paragraph(doc, '实验结果：', font_size=11)
    add_paragraph(doc, '测试准确率：100.00%', font_size=11)
    add_paragraph(doc, '第一个测试样本预测类别：versicolor（变色鸢尾）', font_size=11)
    
    add_heading(doc, '5.3 结果分析', level=2)
    add_paragraph(doc, '（1）模型性能：测试准确率达到100%，说明模型在Iris数据集上表现优秀，能够准确分类所有样本。', font_size=11)
    add_paragraph(doc, '（2）过拟合问题：虽然训练损失较小，但测试准确率达到100%，说明模型没有出现过拟合。这得益于Dropout和Batch Normalization的正则化作用。', font_size=11)
    add_paragraph(doc, '（3）收敛速度：模型在100个epoch内就达到了较高的准确率，Adam优化器和Batch Normalization加速了训练过程。', font_size=11)
    add_paragraph(doc, '（4）网络结构：隐藏层64个神经元足以学习Iris数据集的特征表示，过多的神经元可能导致过拟合。', font_size=11)
    doc.add_paragraph()
    
    # 六、实验结果总结
    add_heading(doc, '六、实验结果总结', level=1)
    summary_points = [
        '1. 前馈神经网络能够有效解决分类问题，在Iris数据集上达到了100%的测试准确率。',
        '2. 反向传播算法是训练神经网络的核心，通过链式法则高效计算梯度。',
        '3. Adam优化器结合动量和自适应学习率，收敛速度快，适用于深度学习任务。',
        '4. 正则化方法（Dropout和Batch Normalization）能够有效防止过拟合，提高模型泛化能力。',
        '5. 网络结构设计需要合理，隐藏层神经元数量过多或过少都会影响模型性能。'
    ]
    for point in summary_points:
        add_paragraph(doc, point, font_size=11)
    doc.add_paragraph()
    
    # 七、实验体会
    add_heading(doc, '七、实验体会', level=1)
    experience_points = [
        '1. 神经网络原理清晰：通过本次实验，我理解了前馈神经网络的结构和反向传播算法的原理，掌握了使用PyTorch构建和训练神经网络的方法。',
        '2. 参数调优重要性：学习率、批次大小、隐藏层神经元数量等超参数对模型性能有显著影响，需要通过实验找到最优配置。',
        '3. 正则化必要性：Dropout和Batch Normalization等正则化技术对于防止过拟合至关重要，能够有效提高模型的泛化能力。',
        '4. 框架优势：PyTorch提供了自动微分功能，大大简化了反向传播的实现，使开发者能够专注于模型设计而非梯度计算。',
        '5. 实践收获：通过手动实现神经网络训练过程，我学会了数据预处理、模型构建、训练循环、模型评估等完整流程。'
    ]
    for point in experience_points:
        add_paragraph(doc, point, font_size=11)
    doc.add_paragraph()
    
    # 八、代码说明
    add_heading(doc, '八、代码说明', level=1)
    
    add_heading(doc, '8.1 核心代码', level=2)
    core_code = """
class FeedforwardNN(nn.Module):
    def __init__(self, input_size, hidden_size, output_size, dropout_rate=0.3):
        super(FeedforwardNN, self).__init__()
        self.layer1 = nn.Linear(input_size, hidden_size)
        self.bn1 = nn.BatchNorm1d(hidden_size)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout_rate)
        self.layer2 = nn.Linear(hidden_size, hidden_size)
        self.bn2 = nn.BatchNorm1d(hidden_size)
        self.output = nn.Linear(hidden_size, output_size)
        
    def forward(self, x):
        x = self.layer1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.layer2(x)
        x = self.bn2(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.output(x)
        return x
    """
    add_code_block(doc, core_code)
    
    add_heading(doc, '8.2 运行方式', level=2)
    add_paragraph(doc, '运行命令：python fnn_iris_classification.py', font_size=11)
    add_paragraph(doc, '运行环境要求：', font_size=11)
    add_paragraph(doc, '（1）PyTorch >= 1.0', font_size=11)
    add_paragraph(doc, '（2）scikit-learn', font_size=11)
    add_paragraph(doc, '（3）numpy', font_size=11)
    doc.add_paragraph()
    
    # 九、附录
    add_heading(doc, '九、附录', level=1)
    add_paragraph(doc, '源代码文件：fnn_iris_classification.py', font_size=11)
    add_paragraph(doc, '数据集：Iris数据集（来自sklearn.datasets）', font_size=11)
    
    doc.save('实验七报告.docx')
    print('实验七报告.docx 已生成')

if __name__ == '__main__':
    create_report()

import fitz  # PyMuPDF

# Initialize a completely empty, valid PDF document in memory
doc = fitz.open()
page = doc.new_page()

# Define our mock financial report text block
financial_data = """NVIDIA CORPORATION
CONDENSED CONSOLIDATED STATEMENTS OF INCOME
(In millions, except per share data)

| Metric | Three Months Ended April 26, 2026 | Three Months Ended April 27, 2025 |
| :--- | :--- | :--- |
| Revenue | $81,615 | $44,062 |
| Cost of revenue | $20,458 | $17,394 |
| Gross profit | $61,157 | $26,668 |
| Operating income | $53,536 | $21,638 |
| Net income | $58,321 | $18,775 |

Footnote: All reported financial statement figures are explicitly scaled in millions of USD. 
Data Center segment revenue for the current three-month quarter reached an all-time record high of $75,200 million.
"""

# Draw the text onto the page layout safely
position = fitz.Point(50, 50)
page.insert_text(position, financial_data, fontsize=11, color=(0, 0, 0))

# Save the true PDF binary to disk
# Updated Line 25
doc.save(r"C:\Rag\real_test_report.pdf")
doc.close()
print("Success! 'real_test_report.pdf' generated successfully.")
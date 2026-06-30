from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Image
)
from reportlab.lib.styles import getSampleStyleSheet
from datetime import datetime


def create_report(filename,
                  prediction,
                  normal_confidence,
                  pneumonia_confidence,
                  advice,
                  original_image,
                  gradcam_image):

    pdf = SimpleDocTemplate(filename)

    styles = getSampleStyleSheet()

    elements = []

    elements.append(Paragraph("<b><font size=18>PNEUMONIA DETECTION REPORT</font></b>", styles['Title']))

    elements.append(Spacer(1,20))

    elements.append(Paragraph(f"<b>Prediction:</b> {prediction}", styles['Normal']))

    elements.append(Spacer(1,10))

    elements.append(Paragraph(
        f"<b>Normal Confidence:</b> {normal_confidence:.2f} %",
        styles['Normal']
    ))

    elements.append(Paragraph(
        f"<b>Pneumonia Confidence:</b> {pneumonia_confidence:.2f} %",
        styles['Normal']
    ))

    elements.append(Spacer(1,20))

    elements.append(Paragraph("<b>Medical Guidance</b>", styles['Heading2']))

    for item in advice:

        elements.append(Paragraph("• " + item, styles['Normal']))

    elements.append(Spacer(1,20))

    elements.append(
        Paragraph(
            "<b>Disclaimer:</b> "
            "This AI prediction is intended for educational purposes only. "
            "Please consult a qualified healthcare professional.",
            styles['Normal']
        )
    )

    elements.append(Spacer(1,20))

    elements.append(
        Paragraph(
            "<b>Generated On:</b> "
            + datetime.now().strftime("%d-%m-%Y %I:%M %p"),
            styles['Normal']
        )
    )

    elements.append(
        Paragraph(
            "<b>Model:</b> Fine-Tuned VGG19",
            styles['Normal']
        )
    )
    elements.append(Spacer(1, 20))

    elements.append(
        Paragraph("<b>Original Chest X-Ray</b>", styles['Heading2'])
    )

    elements.append(
        Image(original_image, width=250, height=250)
    )

    elements.append(Spacer(1, 20))

    elements.append(
        Paragraph("<b>Grad-CAM Visualization</b>", styles['Heading2'])
    )

    elements.append(
        Image(gradcam_image, width=250, height=250)
    )

    pdf.build(elements)
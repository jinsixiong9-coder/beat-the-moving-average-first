set -e
python3 manuscript.py
pdf='tmp/pdfs/轨迹预测的评测陷阱.pdf'
pdfinfo "$pdf"|head -18
pdftotext -layout "$pdf" tmp/pdfs/text.txt
pdftoppm -png -r 126 "$pdf" tmp/pdfs/p
python3 - <<'PY'
from PIL import Image,ImageOps
s=Image.new('RGB',(3*434,2*612),'#DDDDDD')
for n in range(5):
 im=Image.open(f'tmp/pdfs/p-{n+1}.png');im.thumbnail((430,608));s.paste(im,((n%3)*434,(n//3)*612))
s.save('tmp/pdfs/overview.png')
PY

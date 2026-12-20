import json
import sys
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from PIL import Image, ImageDraw

app = Path(sys.argv[1])
assert app.name == 'STRT00002'
sysdir = app / 'sce_sys'
sysdir.mkdir(exist_ok=True)
params = {'applicationCategoryType': 0, 'contentVersion': '01.000.000',
          'localizedParameters': {'defaultLanguage': 'fr-FR',
                                  'fr-FR': {'titleName': 'Strata Native'},
                                  'en-US': {'titleName': 'Strata Native'}},
          'titleId': app.name}
(sysdir / 'param.json').write_text(json.dumps(params, indent=2)+'\n')
im = Image.new('RGB', (1024, 1024), '#08152a')
d = ImageDraw.Draw(im)
for i, color in enumerate(['#4384ff', '#31d4ce', '#dcfff7']):
    y = 690 - i*171
    d.polygon([(145,y),(512,y-157),(879,y),(512,y+157)], fill=color, outline='#08152a', width=22)
im.resize((512,512), Image.Resampling.LANCZOS).save(sysdir / 'icon0.png')
out = app.parent / 'Strata-Native.zip'
with ZipFile(out, 'w', ZIP_DEFLATED) as z:
    for name in ['eboot.bin','sce_module/libc.prx','sce_sys/param.json','sce_sys/icon0.png']:
        z.write(app/name, app.name+'/'+name)
with ZipFile(out) as z:
    assert z.testzip() is None
    print(out, z.namelist())

"""The pictures and questions for a model that can see. The model writes the answers itself (scripts/part_sweep.cpp --answer), and those are what is tested."""
import hashlib
import os
import time
import urllib.error
import urllib.request

from .scripts.part_sweep import PICTURES
from .text import KINDS

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pictures")
# photos that their makers gave away for any use (CC0), from pxhere.com: (archive, where the photo starts in it, bytes, sha256). None shows a person's face
PHOTOS = "https://huggingface.co/datasets/nyuuzyou/pxhere/resolve/9a0820f476ea1ba00f6053e63bc81f24c5eb605f/pxhere-{:06d}.tar"
# (picture, question ...). No picture is in two parts. The names without a number are in this package, drawn by pictures/draw.js
ASK = {
    "train": {
        "invoice": ["What does the library have to pay in total, and by when?"],
        "toys": [(100, 9182720, 599193, "94928f7a8b2670231521c34e6bb63d04f8bff3bb3e28a153951fc85704d255a4"), "What word is spelled here, and what lies around it?"],
        "bars": ["Which day had the most bicycles, and how many more than on the quietest day?"],
        "giraffe": [(300, 103386624, 557846, "e7d525dd533d452fb8d483cc04e1beca4b983466f8473b0bb4416e27669729d4"), "Describe this animal and where it seems to be."],
        "terminal": ["Why did this program stop, and how would you fix it?"],
        "hotel": [(618, 2540544, 537235, "85a07a00bc5686eeb0eed4991b23cfef3195d3c2104d38e92b17410e374d5dbe"), "Describe the building in this photo."],
        "settings": ["Which of these settings are switched on?"],
        "bridge": [(150, 82757632, 1145070, "d3c3989e13868ebe839c41a3229446c24b1b1c12f0d925df48ac5a499ce16662"), "What does this photo show?"],
        "timetable": ["List every train to Port Alder and Eastmere with its platform and remark."],
        "pelican": [(350, 38900224, 480430, "67bb7ab3d79f9b96942dac72afc25c778462b728afb148c9d62d4ab926eb15fc"), "What kind of bird is this? Describe what you can see of it."],
        "flow": ["What happens to a parcel whose seal is broken?"],
        "breakfast": [(450, 48717312, 476879, "a7621d58886f3faf2cd87d75a9974b4b908c369cd167c36165c74a67f138c40d"), "What is on this table?"],
    },
    "valid": {
        "lines": ["In which months is Northport warmer than Southaven?"],
        "ship": [(250, 552448, 840860, "9796355d851a95ed4cf471017a97c2a371ef5064143bc4e029464054900df039"), "What is on the water, and what stands behind it?"],
        "receipt": ["What was bought here, and what did the discount take off?"],
        "horses": [(550, 89509888, 790348, "db95619e9b7b892f420ac3b55c7d1f753b9df31e5579b6d28e70a27518bf0dca"), "What are the animals in this photo doing?"],
        "editor": ["The function should list what runs out soon. What is wrong with the marked line?"],
        "pigeon": [(450, 38498304, 627812, "39913ec7bfafd346a3cdf68856bb5ea71937cfabe9acf6836c29acd42c630101"), "Describe the bird and what it sits on."],
        "form": ["Why can't this form be sent yet? Name everything that has to change."],
        "mortar": [(450, 7218688, 994074, "4a13402867f78a7eac806a021a241c7245b75ed8b72b9fd0f525702f66feceb8"), "What is this object, and what is it used for?"],
        "mail": ["Which of these mails need an answer or action today?"],
        "tank": [(650, 47717376, 1066759, "39a7212dd15fc95adc554db51447364e92ab79a8e524e72c4f576d7c5ab4f1a1"), "What is in this photo, and where might it have been taken?"],
        "plan": ["How do I get from where I am to the kitchen?"],
        "gull": [(300, 39892992, 626998, "a20759fa8f9943e3ac804245e8ebc2f296f3a8038264ac08c8e7ce2e4c25ce3f"), "Describe this photo in two sentences."],
    },
    "test": {
        "pie": ["Which two uses together take more than half of the electricity?", "Write this chart as a table."],
        "goat": [(150, 45095424, 1152139, "84f7b767ee3d8beae97103dfd5a5f3690627860c0c7129403e124449e75b1270"), "Which animal is this, and how can you tell?", "Describe the background of this photo."],
        "stacked": ["How did the lending of children's books change over the years?", "How many books were lent in 2023 in all?"],
        "terrace": [(250, 34931712, 671098, "b65bb31764479b4748da710f01f092e4760b8fe6e57e56eff5a7e6a802ac3b95"), "Describe this place.", "What time of year and weather does this photo suggest, and why?"],
        "scatter": ["Is there a van here that doesn't follow the others? Describe it.", "What does this chart say about how the price changes with age?"],
        "road": [(250, 64475648, 314890, "b537a5bf3c8bd4fc34216583e959ccc30ba64b2a2741771ff78b95bbb0a5be58"), "What does this photo show?", "Would it be safe to drive fast here? Say why."],
        "calendar": ["On which dates is there choir practice, and when is there none?", "What happens on the 19th?"],
        "parrot": [(350, 67280384, 903460, "080a6df2bd33652a8f58037d952766b6b8630c294202a4c0b66c48608af6d4b9"), "What colours does this bird have, and where?", "Write a short caption for this photo."],
        "shop": ["What could I buy here for less than 12?", "Which button would I press to put the olive tree in the basket, and what would the basket cost then?"],
        "tower": [(350, 43426304, 1272273, "0cbf4d04089443b27a48dc61d62701643154e621be0ffda6fdfe3981999471ab"), "Which building could this be? Describe its shape.", "From where was this photo taken?"],
        "files": ["Which file here takes the most room, and which was changed last?", "Two files have nearly the same name. How do they differ?"],
        "bee": [(350, 64119808, 418457, "1bfa2b35733a56fcfc5706dbce314a1329df16a14757c7c2bd3647b8de1e88a4"), "What is the insect in this photo doing?", "Describe the flower."],
        "boarding": ["When do I have to be at which gate at the latest?", "Read out everything on this boarding pass that a traveller needs."],
        "spider": [(450, 64890880, 1241804, "a0d874a9698939c79dceb97a0796e5be311abe0ec5e808727e9ab86f52832cf4"), "What stands in front of this building?", "Describe the building and the season."],
        "menu": ["What can a vegetarian who can't eat nuts order here?", "What would trout, the lamb and a sorbet cost together?"],
        "fruit": [(450, 8217088, 1034139, "a545e70ea2dfaa3f2f2ac49d0d657b501a0a3ccd701a14f87ce76c0bb261262e"), "Which fruits are in the bowl?", "Describe the light and colours of this photo."],
        "lab": ["Which results are over their limits, and by how much?", "Is this water safe to drink? Explain."],
        "ornament": [(550, 27665920, 1050982, "e167152c621e5dbc148c87ca99c3b46ca20834c97581880900480c97d0231026"), "What occasion is this photo about? Name what shows it.", "List the objects you can see."],
        "circuit": ["What current does the battery deliver?", "Describe how these parts are connected."],
        "cat": [(50, 53392384, 208325, "a805b646fb99012dd08923b65a7a3c9790dde9569baad67890c446aeeaf39587"), "What is the animal doing, and what does it lie on?", "What colours can you see in this photo?"],
        "geometry": ["Solve this problem.", "Describe the drawing for someone who can't see it."],
        "flamingo": [(550, 1752576, 1090201, "784f153ead7b3baf441678f2b981bba74d337b07c2dc3447f445b50719816c2f"), "Which bird is this, and how does it stand?", "Describe the water."],
        "dashboard": ["Which server has a problem, and what probably caused it?", "What should be looked at next, after the failing server?"],
        "coffee": [(100, 2219520, 355278, "1da44cfd140eae22b05203edf02b87c3d10d9d10b18b710fec0da21b35e5e8ab"), "What is happening in this photo?", "What would the next minute of this scene look like?"],
    },
}
ALL_KINDS = {**KINDS, PICTURES: "pictures"}   # what a run on a model that can see is read on


def bytes_of(url, start, size):
    """a piece of a file on the web. The server may ask for patience"""
    for wait in (5, 20, 60, 120, 0):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"Range": f"bytes={start}-{start + size - 1}"})) as r:
                return r.read(size)
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503, 504) or not wait:
                raise
            time.sleep(max(wait, min(300, int(e.headers.get("Retry-After") or 0))))


def every(folder, get=bytes_of):
    """{part: [[path, question], ...]}: a question about each picture in turn, so that the first few are already of every kind"""
    out = {}
    for part, L in ASK.items():
        rows = []
        for n, (*photo, first) in ((n, (q[0], q[1:]) if isinstance(q[0], tuple) else (q,)) for n, q in L.items()):
            if photo:
                a, start, size, sha = photo[0]
                p = os.path.join(folder, f"photo-{n}.jpg")
                if not os.path.isfile(p):
                    os.makedirs(folder, exist_ok=True)
                    try:
                        b = get(PHOTOS.format(a), start, size)
                    except OSError as e:
                        raise SystemExit(f"wicktrim: could not download the photos to test on ({e}). Try again later: what is there is kept.")
                    with open(p + ".part", "wb") as f:
                        f.write(b)
                    os.replace(p + ".part", p)
                with open(p, "rb") as f:
                    if hashlib.sha256(f.read()).hexdigest() != sha:
                        raise SystemExit(f"wicktrim: {p} is not the photo it was when WickTrim was made. Take it away and try again.")
            else:
                p = os.path.join(HERE, part, n + ".png")
            rows.append([(p, q) for q in first])
        out[part] = [list(r[i]) for i in range(max(map(len, rows))) for r in rows if i < len(r)]
    return out

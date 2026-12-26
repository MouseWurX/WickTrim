"""--save: copy the finished files and their report to a Hugging Face page of the person's own. Off unless asked for. The page is made private, and nothing of
the work folder goes there."""
import os
import re

from . import net


def place(where):
    """'NAME/REPO' or None. Checked before a long run, not after it"""
    if where and not re.fullmatch(r"[\w.-]+/[\w.-]+", where):
        raise SystemExit(f"wicktrim: --save wants a Hugging Face page of yours, like yourname/my-model, not '{where}'")
    return where or None


def ready(where, api):
    """make the page, so that a wrong name or a token without the right to write is found before the run"""
    from huggingface_hub.errors import HfHubHTTPError, LocalTokenNotFoundError
    try:
        api.whoami()
        api.create_repo(where, private=True, exist_ok=True)
    except (HfHubHTTPError, LocalTokenNotFoundError) as e:
        raise SystemExit(f"wicktrim: can't save to {where}. Set HF_TOKEN to a token of yours that may write there ({str(e).splitlines()[0]})")


def finished(out, info):
    """the files worth keeping: the model, its picture reader, and the report"""
    return [f for f in (info["file"], info.get("eye"), "report.md", "report.json") if f and os.path.isfile(os.path.join(out, f))]


def send(where, out, info, api):
    for f in finished(out, info):
        net.again(lambda f=f: api.upload_file(path_or_fileobj=os.path.join(out, f), path_in_repo=f, repo_id=where, commit_message=f"WickTrim: {f}"), f"saving {f}")
    return f"https://huggingface.co/{where}"

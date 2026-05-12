# import os, sys
# src_path = os.sep.join(os.path.abspath('').split(os.sep)[:-1])
# sys.path.append(src_path)

import html
import re
import unicodedata
from string import punctuation

from bs4 import BeautifulSoup

limited_punctuation = "()*+-:;=[]^`{|}~"

templates = []
templates_file = "templates.txt"
with open(templates_file) as f:
    for line in f:
        templates.append(line.strip())


def clean_comp(txt):
    txt = txt.lower()
    txt = txt.replace("-", " ")
    return txt


def remove_templates(txt):
    for temp in templates:
        txt = txt.replace(temp, " ")
    return txt


def clean_urls(text):
    text = " ".join([block for block in text.split() if len(block) <= 64][:2048])
    pattern = r"\b(?:\S+(?:://)|www\.)\S+\b"
    cleaned_text = re.sub(pattern, " ", text)
    return cleaned_text


def clean_unicode(txt):
    nfkd_norm = unicodedata.normalize("NFKD", txt)
    txt = nfkd_norm.encode("ASCII", "ignore").decode("utf-8")
    return txt


def clean_html(txt):
    txt = html.unescape(txt)
    try:
        no_tags = BeautifulSoup(txt, features="html.parser").get_text()
    except Exception:
        html_tags = re.compile(r"<[^>]+>")
        no_tags = html_tags.sub(" ", txt)
    return no_tags


def rename_time(txt):
    patt = r"\d{1,2}\:\d{2}\:\d{2}"  # hh:mm:ss
    micro_patt = r"\d{1,2}\:\d{2}\:\d{2}.\d+"  # hh:mm:ss.mmm
    text = re.sub(patt, "", re.sub(micro_patt, "", txt))
    return text


def rename_date(txt):
    patt = r"\d{2,4}[\./\-]\d{1,2}[\./\-]\d{2,4}"  # dd[./]mm[./]yy[yy]
    return re.sub(patt, "", txt)


def lrs(s):
    n = len(s)
    lrs = ""
    for i in range(n):
        for j in range(i + 1, n):
            x = 0
            while j + x < n and s[i + x] == s[j + x]:
                x += 1
                if x > len(lrs):
                    lrs = s[i : i + x]
    return lrs


def clean_description(x):
    pattern = re.compile(r"--- Description ---(.*)", re.DOTALL)
    match = pattern.search(x)
    if match is None:
        return x
    x = match.group(1)
    return x


def find_long_text(x):
    sub1 = "--Long text fields--"
    sub2 = "--End long text fields--"
    if sub1 in x and sub2 in x:
        x = "".join(x.split(sub1)[1].split(sub2)[0])
    return x


def full_description(x):
    full_desc = "Full description"
    if full_desc in x:
        x = x.split(full_desc)[1]
    return x


def basic_cleaning(txt, problem_description_text=False):
    if problem_description_text:
        txt = clean_description(txt)
    txt = txt.lower()
    txt = txt.replace("<", " <")
    txt = txt.replace(">", "> ")
    txt = clean_html(txt)
    txt = remove_templates(txt)
    txt = clean_unicode(txt)
    txt = rename_date(txt)
    txt = rename_time(txt)
    txt = re.sub(r"[a-z]{2}\d{8,}", "", txt)  # Remove cb user

    # Remove big words 15+ chars, 6+digits
    words = txt.split()[:2048]
    words_to_include = []
    for idx, word in enumerate(words):
        word = word.strip()
        word_len = len(word)

        # remove single letter hanging punctuation
        if word_len == 1 and word in punctuation:
            continue
        # remove ids which are alphanumeric in nature
        if word_len >= 20 and word.isalnum():
            continue

        if not ((word_len >= 32) or (word.isdigit() and word_len >= 6)):
            words_to_include.append(word)
    #            if '.' in word:
    #                dotted_word = re.sub(r'\.', '', word) # version number, d.d.ds, or package names
    #                if dotted_word.isalnum() and not dotted_word.isalpha():
    #                    if word[-1] != '.' and len(dotted_word) > 1: # make sure "1." isn't there
    #                        words_to_include.append(word)
    #                elif dotted_word.isalnum(): #word[-1] == '.' and len(dotted_word) > 1 and token[-2] in set('abcdefghijklmnoprstuvwxyz'):
    #                    for sub_word in word.split('.'):
    #                        words_to_include.append(sub_word)
    #            else:
    #                words_to_include.append(word)

    txt = " ".join(words_to_include)
    # replace with space for limited punctuations -=`
    txt = re.sub(f"[{re.escape(limited_punctuation)}]", " ", txt)
    txt = re.sub(" +", " ", txt)

    """
    # Remove longest repeating substring
    sub = lrs(txt).strip()
    sub_words = sub.split()
    if len(sub_words) > 3:
        idx = txt.index(sub)
        if txt[idx+len(sub)] != " ":
            sub = " ".join(sub.split()[:-1])

        start_index = txt.index(sub)
        txt = txt[: start_index] + txt[start_index + len(sub) + 1:]
    """
    txt = txt.strip()
    return txt

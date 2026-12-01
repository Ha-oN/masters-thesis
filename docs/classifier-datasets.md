# Purpose
This document explains the datasets and data used for a first classifer.


# Source
potential datasets: 
- SmartMedia News Dataset https://reclab.idi.ntnu.no/dataset/ -> but all articles come from adressa directly
    - 
- Norsk aviskorpus https://www.nb.no/sprakbanken/ressurskatalog/oai-nb-no-sbr-4/ -> several news outlet this time 
    - saved as `articles.zip` in hugging-face see script?
    - sample saved in data/sample/articles -> path to .xml article `articles_sample.zip` -> `nak_2012` -> four examples .tar.gz two for adressa and two for Aftenposten one per language ie one in bokmal and one in nynorsk 
        -  articles from 2012 to 2019, 
        -  11 news outlets
             |Acronyms.| Outlet |
            |:-------:|:------:|
            | AA| Adresseavisen|
             |AP| Aftenposten|
             |BT| Bergen Tidende|
             |DA| Dagsavisen|
             |DB| Dagbladet|
             |DN| Dagens Næringsliv|
             |FV| Fedrelandsvennen|
             |MB| Morgenbladet|
             |NL| Nordlys|
             |SA| Stavenger Aftenblad|
             |VG| VG|
        - for all outlets we have articles both in bokmal (nob) and in nynorsk (nno) (more in bokmal than the other, and exceptfor some years)
        - articles.zip is organised as follows:
            - 'articles.zip' -> `nak._<year>` -> `<XX>-<year>-<LLL>.tar.gz`with XX being the two letter outlet in miniscule, year the year, LLL the language either nno or nob -> `<XX>-<date>-<article-id>.xml`the article written in the .xml format
            - a typical article has: 

| Section | XML Element / Attribute | Example Value(s) | Presence / Behavior Across Dataset |
| :--- | :--- | :--- | :--- |
| **Header** | `attribute[name="file"]` | `AA-20120104-218289.xml` | Always present; matches the XML filename (`<source>-<YYYYMMDD>-<id>.xml`). |
| **Header** | `attribute[name="url"]` | `http://fotball.adressa.no/...` | Always present; includes an extra `frk` attribute (e.g., `frk="170 12 13 1038"`). |
| **Header** | `attribute[name="source"]` | `AA` | Always present; newspaper code (e.g., `AA` for *Adresseavisen*). |
| **Header** | `attribute[name="date"]` | `2012-01-04 14:23` or `2012-01-14` | Always present; includes `HH:MM` on regular news/sports articles, date-only on travel/gallery pieces (`kortreist`). |
| **Header** | `attribute[name="author"]` | `Eirik Nesset Hjelvik` or `""` | Always present as a tag, but value is empty when uncredited or in travel galleries. |
| **Header** | `attribute[name="gender"]` | `M`, `U` | Always present; `M` (Male) when author is named, `U` (Unknown) when author is empty. |
| **Header** | `attribute[name="class1"]` | `fotball,incoming`, `sport,langrenn` | Always present; comma-separated URL path/topic tags. |
| **Header** | `attribute[name="class2"]` | `""` | Always present as a tag |
| **Header** | `attribute[name="language"]` | `nno` | Always present; ISO 639-3 language code (`nno` = Nynorsk). |
| **Body** | `div[type="title"][level="1"]` | `Ungt Hareid-talent blir Hødd-spelar` | Always present; main article headline. |
| **Body** | `div[type="ingress"]` | `Etter to sesongar på Hareid...` | Always present; lead paragraph / summary deck. |
| **Body** | `div[type="author"]` | `Jørn-Arne Tomasgard` or empty | Always present; mirrors `header` author value (empty if uncredited). |
| **Body** | `div[type="date"]` | `Publisert: 04.01.2012 kl. 14:23` or `14.01.2012` | Always present; raw scraped date string from the webpage. |
| **Body** | `div[type="caption"]` | `<p>BRONSE: Sjur Røthe...</p>` | Always present; contains one or more `<p>` tags with image captions and photo credits. |
| **Body** | `div[type="text"]` | `<p>Hareid-talentet...</p>` | **Conditional:** Present in standard articles (can appear multiple times split by subheadings), **omitted completely** in photo-gallery articles (`kortreist`). |
| **Body** | `div[type="title"][level="3"]` | `Erfaren spelar` | **Optional:** Appears between `div[type="text"]` blocks as an in-article subheading. |




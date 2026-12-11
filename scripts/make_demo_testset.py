# ruff: noqa: E501  (data table of verbatim quotes)
"""Hand-written demo testset (no API needed), so the retrieval grid and the dashboard can run
before the synthetic testset exists. Evidence quotes are copied from the corpus and located
automatically; the script fails loudly if a quote is not found.

    uv run python scripts/make_demo_testset.py
    uv run rag-bench run-retrieval --run demo --testset data/testset/demo_questions.jsonl
"""

from rag_bench.paths import CORPUS_FILE, TESTSET_DIR
from rag_bench.schema import Question, Span, load_documents, write_jsonl
from rag_bench.testset import locate_quote

# (question, answer, type, [(doc_id, verbatim quote), ...])
ITEMS = [
    ("What failure forced the Apollo 13 crew to abort the lunar landing?",
     "An oxygen tank in the service module exploded.", "factual",
     [("apollo-13", "the landing was aborted after an oxygen tank in the service module (SM) exploded two days into the mission")]),
    ("How much usable fuel did the Apollo 11 lunar module have left when it landed?",
     "216 pounds (98 kg)", "factual",
     [("apollo-11", "the lunar module had landed safely on the Moon with 216 pounds (98 kg) of usable fuel remaining")]),
    ("How long did Yuri Gagarin's Vostok 1 flight last from launch to landing?",
     "108 minutes", "factual", [("vostok-1", "The flight took 108 minutes from launch to landing.")]),
    ("On what date was Sputnik 1 launched?", "4 October 1957", "factual",
     [("sputnik-1", "It was launched into an elliptical low Earth orbit by the Soviet Union on 4 October 1957")]),
    ("What flaw in Hubble's main mirror compromised the telescope after launch?",
     "It was ground incorrectly, causing spherical aberration.", "factual",
     [("hubble-space-telescope", "its main mirror had been ground incorrectly, resulting in spherical aberration")]),
    ("When did Voyager 1 enter interstellar space?", "August 25, 2012", "factual",
     [("voyager-1", "Voyager 1 crossed the heliopause and entered interstellar space on August 25, 2012")]),
    ("Which spacecraft carried Valentina Tereshkova and when did she fly?",
     "Vostok 6, on 16 June 1963", "factual",
     [("valentina-tereshkova", "having flown a solo mission on Vostok 6 on 16 June 1963")]),
    ("What component failure caused the Space Shuttle Challenger disaster?",
     "The O-ring seals in a joint of the right solid rocket booster.", "factual",
     [("space-shuttle-challenger-disaster", "The cause of the disaster was the failure of the primary and secondary O-ring seals in a joint in the right Space Shuttle Solid Rocket Booster (SRB).")]),
    ("What damaged Columbia's left wing during its final launch?",
     "A piece of insulating foam from the external tank.", "factual",
     [("space-shuttle-columbia-disaster", "a piece of the insulating foam broke off from the Space Shuttle external tank and struck the thermal protection system tiles on the orbiter's left wing")]),
    ("How far above Pluto's surface did New Horizons fly during its flyby?",
     "12,500 km (7,800 mi)", "factual",
     [("new-horizons", "it flew 12,500 km (7,800 mi) above the surface of Pluto")]),
    ("By how much did the DART impact shorten Dimorphos's orbital period?",
     "32 minutes", "factual",
     [("double-asteroid-redirection-test", "the impact shortened Dimorphos's orbital period by 32 minutes")]),
    ("When did Mir leave orbit, and why?", "March 2001, after funding was cut off.", "factual",
     [("mir", "Mir was deorbited in March 2001 after funding was cut off.")]),
    ("Where did debris from Skylab fall when the station re-entered?",
     "Across the Indian Ocean and Western Australia.", "factual",
     [("skylab", "scattering debris across the Indian Ocean and Western Australia")]),
    ("In which crater did the Curiosity rover land?", "Gale crater", "factual",
     [("curiosity-rover", "landed on Aeolis Palus inside Gale crater on Mars on August 6, 2012")]),
    ("When did OSIRIS-REx collect its sample from Bennu?", "20 October 2020", "factual",
     [("osiris-rex", "On 20 October 2020, OSIRIS-REx touched down on Bennu and successfully collected a sample.")]),
    ("When did Hayabusa2 reach the asteroid Ryugu?", "27 June 2018", "factual",
     [("hayabusa2", "rendezvoused in space with near-Earth asteroid 162173 Ryugu on 27 June 2018")]),
    ("Which reached its target body first: Hayabusa2 at Ryugu or New Horizons at Pluto?",
     "New Horizons (July 2015) before Hayabusa2 (June 2018).", "multi_hop",
     [("hayabusa2", "rendezvoused in space with near-Earth asteroid 162173 Ryugu on 27 June 2018"),
      ("new-horizons", "On July 14, 2015, at 11:49 UTC, it flew 12,500 km")]),
    ("How many years passed between Sputnik 1's launch and Valentina Tereshkova's flight?",
     "About six years (1957 to 1963).", "multi_hop",
     [("sputnik-1", "It was launched into an elliptical low Earth orbit by the Soviet Union on 4 October 1957"),
      ("valentina-tereshkova", "having flown a solo mission on Vostok 6 on 16 June 1963")]),
    ("Which space station came down first, Skylab or Mir?", "Skylab (1979), long before Mir (2001).",
     "multi_hop",
     [("skylab", "it disintegrated in the atmosphere on July 11, 1979"),
      ("mir", "Mir was deorbited in March 2001 after funding was cut off.")]),
    ("What brand of wristwatch did the Vostok 1 recovery team wear?", "", "unanswerable", []),
    ("How many cups of coffee were served in Mission Control during the Apollo 13 crisis?", "",
     "unanswerable", []),
    ("What was the name of the cafeteria at the Chandrayaan-3 mission control centre?", "",
     "unanswerable", []),
]  # fmt: skip


def main() -> None:
    docs = {d.doc_id: d for d in load_documents(CORPUS_FILE)}
    questions = []
    counters: dict[str, int] = {}
    for question, answer, qtype, evidence in ITEMS:
        spans = []
        for doc_id, quote in evidence:
            loc = locate_quote(docs[doc_id].text, quote)
            if loc is None:
                raise SystemExit(f"quote not found in {doc_id}: {quote[:60]!r}")
            spans.append(Span(doc_id, *loc))
        n = counters[qtype] = counters.get(qtype, -1) + 1
        split = "test" if n % 3 == 2 else "dev"
        questions.append(Question(f"demo-{qtype[0]}{n:02d}", question, answer, qtype, spans, split))
    out = TESTSET_DIR / "demo_questions.jsonl"
    write_jsonl(out, (q.to_dict() for q in questions))
    print(f"{len(questions)} questions -> {out}")


if __name__ == "__main__":
    main()

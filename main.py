"""
Sentinel: Risk Intelligence Suite - one program, two tools:

  1) Entity research : database search + web search + Gemini analysis (person/company)
  2) Risk level check: ML model predicts Low/Medium/High supervision risk for an NIJ record ID
  3) (Re)train the ML model

Run:  python main.py
"""
import logging
import sys

import config

# Some Windows consoles cannot print emojis/UTF-8 by default
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

try:  # load GEMINI_API_KEY from a .env file if python-dotenv is installed
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s",
                    filename=config.LOG_FILE)

DISCLAIMER = ("Research/education project only. Outputs are NOT validated risk tools and must "
              "not be used for hiring, parole, sanctions or any real decision.")


# ----------------------------------------------------------------------------------------
# Option 1: entity research
# ----------------------------------------------------------------------------------------
def run_entity_research():
    # Imported here so the ML option still works if these libraries are not installed
    from entity_search import search
    from researcher import research
    from llm import analyze_research
    from web_search import web_search

    query = input("\n🔎 Enter a person or company to research: ").strip()
    if not query:
        print("No input provided.")
        return
    logging.info(f"Research query received: {query}")

    # Database search
    try:
        results = search(query)
        logging.info(f"Database search completed. Found {len(results)} matches")
    except FileNotFoundError as e:
        logging.error(str(e))
        print(f"❌ {e}")
        return
    except Exception as e:
        logging.error(f"Search failed: {e}")
        print(f"❌ An error occurred during the search: {e}")
        return

    print("\n" + "=" * 60 + "\n🔎 DATABASE SEARCH\n" + "=" * 60)
    print(f"Entity: {query}")
    print(f"Potential matches: {len(results)}")

    # Web search (web_results always exists, even when the search fails)
    print("\n" + "=" * 60 + "\n🌐 WEB SEARCH\n" + "=" * 60)
    web_results = web_search(query)
    for i, result in enumerate(web_results, 1):
        print(f"\n[{i}] {result.get('title')}")
        print(f"    🔗 {result.get('href')}")
        print(f"    {result.get('body')}")
    if not web_results:
        print("No web results.")

    # Rule-based research report
    try:
        report = research(query, results)
        logging.info("Research completed successfully")
    except Exception as e:
        logging.error(f"Research failed: {e}")
        print(f"❌ An error occurred during the research: {e}")
        return

    print("\n" + "=" * 60 + "\n📋 FINAL REPORT\n" + "=" * 60)
    print(f"\n👤 Entity: {report['entity']['name']}")
    print(f"🔍 Matches: {report['matches']['count']}")
    print(f"📚 Sources: {report['sources']['count']}")
    print("\n--- Risk Assessment ---")
    print(f"⚠️  Risk Categories: {report['risk_assessment']['categories']}")
    print(f"📊 Confidence: {report['risk_assessment']['confidence']}")
    print(f"🧩 Identity Confidence: {report['risk_assessment']['identity_confidence']}")
    print("\n--- Verification ---")
    print(f"⚡ Conflicts: {report['verification']['conflicts']}")
    print("\n--- Summary ---")
    print(report["summary"])

    # Gemini analysis
    print("\n" + "=" * 60 + "\n🤖 AI RISK ANALYSIS\n" + "=" * 60)
    try:
        ai = analyze_research(report, web_results)
        logging.info("AI analysis completed successfully")
        print(f"\n👤 Entity: {ai['entity']}")
        print(f"📊 Confidence: {ai['confidence']}")
        print(f"⚠️  Risk Categories: {ai['risk_categories']}")
        print(f"⚡ Conflicts: {ai['conflicts']}")
        print(f"📚 Evidence Reliability: {ai['evidence_reliability']}")
        print("\n📝 Overall Assessment:")
        print(ai["overall_assessment"])
    except Exception as e:
        logging.error(f"AI analysis failed: {e}")
        print(f"❌ AI analysis failed: {e}")
        print("   (Check that GEMINI_API_KEY is set. The database report above is still valid.)")

    print("\n" + "=" * 60 + "\n✅ RESEARCH COMPLETE\n" + "=" * 60)


# ----------------------------------------------------------------------------------------
# Options 2 and 3: ML risk level
# ----------------------------------------------------------------------------------------
def get_model(force_retrain=False):
    import ml_model
    bundle = None if force_retrain else ml_model.load_bundle()
    if bundle is None:
        print("\nTraining the models (this can take a few minutes)...")
        bundle = ml_model.run_training(show=False)
    return bundle


def run_risk_checker():
    import ml_model
    try:
        bundle = get_model()
        prepared = ml_model.load_and_prepare()
    except FileNotFoundError as e:
        print(f"❌ {e}")
        return

    print(f"\nModel in use: {bundle['best_name']}")
    print("Enter an ID from the NIJ dataset. Type 'b' to go back.")
    while True:
        text = input("\nEnter ID: ").strip()
        if text.lower() == "b":
            return
        if not text.isdigit():
            print("Please enter a number.")
            continue
        out = ml_model.predict_by_id(bundle, int(text), prepared)
        if out is None:
            print("ID not found in the dataset.")
            continue
        print(f"\nID {out['id']}  [{out['split']}]")
        print(f"  Predicted risk level: {out['predicted'].upper()}")
        print("  Chances:", ", ".join(f"{k} {v * 100:.0f}%" for k, v in out["chances"].items()))
        print(f"  Recorded score in dataset: {out['true_score']:.0f}/10")
        print(f"  {DISCLAIMER}")


# ----------------------------------------------------------------------------------------
# Menu
# ----------------------------------------------------------------------------------------
def main():
    logging.info("Program started")
    print("\n" + "=" * 60 + "\n  SENTINEL  |  RISK INTELLIGENCE SUITE\n" + "=" * 60)
    print(DISCLAIMER)

    while True:
        print("\n[1] Research a person/company (database + web + Gemini)")
        print("[2] Check a risk level by NIJ record ID (ML model)")
        print("[3] Retrain the ML model")
        print("[q] Quit")
        choice = input("Choose: ").strip().lower()

        if choice == "1":
            run_entity_research()
        elif choice == "2":
            run_risk_checker()
        elif choice == "3":
            get_model(force_retrain=True)
        elif choice == "q":
            print("Goodbye!")
            break
        else:
            print("Please choose 1, 2, 3 or q.")


if __name__ == "__main__":
    main()

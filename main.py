"""
Sentinel: Risk Intelligence Suite - one program, two tools:

  1) Entity research : database search + web search + LLM analysis (local Llama or Gemini)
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
# Option 1: entity research (all the work happens in pipeline.py)
# ----------------------------------------------------------------------------------------
def run_entity_research():
    from pipeline import run_research  # imported here so the ML option works without these libraries

    query = input("\n🔎 Enter a person or company to research: ").strip()
    if not query:
        print("No input provided.")
        return
    logging.info(f"Research query received: {query}")
    country = input("   Country, if known (Enter to skip): ").strip()
    dob = input("   Date of birth YYYY-MM-DD, if known (Enter to skip): ").strip()

    print("\nResearching (database + web + LLM). A local Llama can take a minute...\n")
    out = run_research(query, country, dob)

    print("=" * 60)
    print(out["markdown"])
    print("=" * 60)
    if out["files"]:
        print(f"💾 Report saved to:\n   {out['files'][0]}\n   {out['files'][1]}")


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
        print("\n[1] Research a person/company (database + web + LLM report)")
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

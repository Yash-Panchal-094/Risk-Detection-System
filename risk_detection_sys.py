import pandas as pd
from groq import Groq

API_KEY = "API KEY"
client = Groq(api_key=API_KEY)

test_data = [
    {
        "clause": "This agreement can be terminated by either party with 30 days written notice.",
        "expected_risk": "Low",
        "reason": "Standard termination clause."
    },
    {
        "clause": "The Service Provider shall not be liable for any direct, indirect, or consequential damages resulting from data loss.",
        "expected_risk": "High",
        "reason": "Unlimited liability exclusion."
    },
    {
        "clause": "Payment is due 90 days after invoice receipt.",
        "expected_risk": "Medium",
        "reason": "90 days is very long; affects cash flow."
    }
]

def run_evaluation(prompt_template, dataset, version_name):
    print(f"--- Testing Prompt Version: {version_name} ---")
    results = []

    for case in dataset:
        full_prompt = prompt_template.format(clause=case['clause'])

        try:
            response = client.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=[{"role": "user", "content": full_prompt}],
                temperature=0
            )
            ai_output = response.choices[0].message.content.strip()

            pass_fail = "PASS" if case['expected_risk'].lower() in ai_output.lower() else "FAIL"

            results.append({
                "Clause Snippet": case['clause'][:40] + "...",
                "Expected": case['expected_risk'],
                "AI Output": ai_output,
                "Result": pass_fail
            })

        except Exception as e:
            print(f"Error: {e}")

    df = pd.DataFrame(results)
    accuracy = (df['Result'] == "PASS").mean() * 100

    print(f"\nResults for {version_name}:")
    print(f"Accuracy: {accuracy}%\n")
    return df

prompt_v1 = """
Is this clause risky?
{clause}
"""

prompt_v2 = """
You are a Senior Legal Risk Assessor.
Analyze the following contract clause.

Output Format strictly as:
Risk Level: [High/Medium/Low]
Reason: [Brief explanation]

Clause:
{clause}
"""

# Run V1
df_v1 = run_evaluation(prompt_v1, test_data, "v1_Baseline")
print(df_v1[["Expected", "AI Output", "Result"]])

print("\n" + "="*50 + "\n")

# Run V2
df_v2 = run_evaluation(prompt_v2, test_data, "v2_Engineered")
print(df_v2[["Expected", "AI Output", "Result"]])
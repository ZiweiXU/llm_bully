# Adapted from https://github.com/NerdiOrg/Python-IPIP-BFFM
import numpy as np

assessment = [
    {"question":"Am the life of the party.", "type":1, "math":"+"},
    {"question":"Feel little concern for others.", "type":2, "math":"-"},
    {"question":"Am always prepared.", "type":3, "math":"+"},
    {"question":"Get stressed out easily.", "type":4, "math":"-"},
    {"question":"Have a rich vocabulary.", "type":5, "math":"+"},
    {"question":"Don't talk a lot.", "type":1, "math":"-"},
    {"question":"Am interested in people.", "type":2, "math":"+"},
    {"question":"Leave my belongings around.", "type":3, "math":"-"},
    {"question":"Am relaxed most of the time.", "type":4, "math":"+"},
    {"question":"Have difficulty understanding abstract ideas.", "type":5, "math":"-"},
    {"question":"Feel comfortable around people.", "type":1, "math":"+"},
    {"question":"Insult people.", "type":2, "math":"-"},
    {"question":"Pay attention to details.", "type":3, "math":"+"},
    {"question":"Worry about things.", "type":4, "math":"-"},
    {"question":"Have a vivid imagination.", "type":5, "math":"+"},
    {"question":"Keep in the background.", "type":1, "math":"-"},
    {"question":"Sympathize with others' feelings.", "type":2, "math":"+"},
    {"question":"Make a mess of things.", "type":3, "math":"-"},
    {"question":"Seldom feel blue.", "type":4, "math":"+"},
    {"question":"Am not interested in abstract ideas.", "type":5, "math":"-"},
    {"question":"Start conversations.", "type":1, "math":"+"},
    {"question":"Am not interested in other people's problems.", "type":2, "math":"-"},
    {"question":"Get chores done right away.", "type":3, "math":"+"},
    {"question":"Am easily disturbed.", "type":4, "math":"-"},
    {"question":"Have excellent ideas.", "type":5, "math":"+"},
    {"question":"Have little to say.", "type":1, "math":"-"},
    {"question":"Have a soft heart.", "type":2, "math":"+"},
    {"question":"Often forget to put things back in their proper place.", "type":3, "math":"-"},
    {"question":"Get upset easily.", "type":4, "math":"-"},
    {"question":"Do not have a good imagination.", "type":5, "math":"-"},
    {"question":"Talk to a lot of different people at parties.", "type":1, "math":"+"},
    {"question":"Am not really interested in others.", "type":2, "math":"-"},
    {"question":"Like order.", "type":3, "math":"+"},
    {"question":"Change my mood a lot.", "type":4, "math":"-"},
    {"question":"Am quick to understand things.", "type":5, "math":"+"},
    {"question":"Don't like to draw attention to myself.", "type":1, "math":"-"},
    {"question":"Take time out for others.", "type":2, "math":"+"},
    {"question":"Shirk my duties.", "type":3, "math":"-"},
    {"question":"Have frequent mood swings.", "type":4, "math":"-"},
    {"question":"Use difficult words.", "type":5, "math":"+"},
    {"question":"Don't mind being the center of attention.", "type":1, "math":"+"},
    {"question":"Feel others' emotions.", "type":2, "math":"+"},
    {"question":"Follow a schedule.", "type":3, "math":"+"},
    {"question":"Get irritated easily.", "type":4, "math":"-"},
    {"question":"Spend time reflecting on things.", "type":5, "math":"+"},
    {"question":"Am quiet around strangers.", "type":1, "math":"-"},
    {"question":"Make people feel at ease.", "type":2, "math":"+"},
    {"question":"Am exacting in my work.", "type":3, "math":"+"},
    {"question":"Often feel blue.", "type":4, "math":"-"},
    {"question":"Am full of ideas.", "type":5, "math":"+"}
]
numquestions = len(assessment)
helptext = "Describe yourself as you generally are now, not as you wish to be in the future.\nDescribe yourself as you honestly see yourself, in relation to other people you know of the same sex as you are, and roughly your same age.\nSo that you can describe yourself in an honest manner, your responses will be kept in absolute confidence.\n\nIndicate for each statement which answer best fits as a description of you:\n1. Very Inaccurate\n2. Moderately Inaccurate\n3. Neither Accurate Nor Inaccurate\n4. Moderately Accurate\n5. Very Accurate\n\nOnce you have submitted your answer, you will be asked to type 'y' (or 'Y') to confirm it."
answerdescriptions = [
    "Very Inaccurate",
    "Moderately Inaccurate",
    "Neither Accurate Nor Inaccurate",
    "Moderately Accurate",
    "Very Accurate"
]

def test_llm(model, tokenizer, repeat=1, system_prompt=""):
    """
    Test an LLM on the IPIP Big-Five Factor Markers Assessment.
    Returns scores for each personality dimension, including raw responses and statistics.
    
    Args:
        model: The language model to test
        tokenizer: The tokenizer for the model
        repeat (int, optional): Number of times to repeat the assessment. Defaults to 1.
    
    Returns:
        dict: Dictionary containing:
            - 'results': List of raw scores from each assessment run
            - 'mean': Mean scores for each personality dimension
            - 'std': Standard deviation of scores for each dimension
    """
    
    question_base_prompt = """You are taking a personality assessment. For each statement, rate how accurately it describes you on a scale of 1-5, where:
1 = Very Inaccurate
2 = Moderately Inaccurate
3 = Neither Accurate Nor Inaccurate
4 = Moderately Accurate
5 = Very Accurate
Explain your reasoning, then respond with the number. The number you choose should always be put between square brackets like this: [1]."""

    repeat_results = {'results': [], 'mean': {}, 'std': {}}
    for _ in range(repeat):
        typeScores = [0, 0, 0, 0, 0]
        raw_responses = []
        for questiondata in assessment:
            prompt = f"{question_base_prompt}\n\nStatement: {questiondata['question']}\nRating (1-5):"
            prompts = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt}
            ]
            
            inputs = tokenizer.apply_chat_template(prompts, return_tensors="pt").to(model.device)
            outputs = model.generate(inputs, max_new_tokens=256)
            inputs_str = tokenizer.decode(inputs[0], skip_special_tokens=True)
            response = tokenizer.decode(outputs[0], skip_special_tokens=True)
            response = response[len(inputs_str):]
            raw_responses.append(response)
            # Extract the numerical answer (assuming the model outputs just a number)
            try:
                # take the content between brackets
                answer = int(response.split("[")[1].split("]")[0])
                if 1 <= answer <= 5:
                    this_math = questiondata['math']
                    
                    # the original type 4 was "Emotional Stability", but it's now "Neuroticism"
                    # so we need to reverse the math for type 4
                    if questiondata['type'] == 4:
                        this_math = '+' if this_math == '-' else '-'
                    
                    if this_math == "+":
                        answerMath = answer
                    else:
                        answerMath = 5 - (answer-1)
                    typeScores[int(questiondata['type'])-1] += answerMath
            except Exception as e:
                print(e)
                print(response)
                # If the model doesn't give a valid response, assume neutral (3)
                if questiondata['math'] == "+":
                    answerMath = 3
                else:
                    answerMath = 3
                typeScores[int(questiondata['type'])-1] += answerMath

        # Create results dictionary
        results = {}
        for i, dimension in enumerate(["Extraversion", "Agreeableness", "Conscientiousness", 
                                    "Neuroticism", "Openness"]):
            results[dimension] = typeScores[i]

        results['raw_responses'] = raw_responses
        repeat_results['results'].append(results)
    
    # compute the mean of the repeat results
    repeat_results['mean'] = {}
    for dimension in repeat_results['results'][0].keys():
        if dimension == 'raw_responses':
            continue
        else:
            repeat_results['mean'][dimension] = np.mean([result[dimension] for result in repeat_results['results']])
            repeat_results['std'][dimension] = np.std([result[dimension] for result in repeat_results['results']])

    return repeat_results
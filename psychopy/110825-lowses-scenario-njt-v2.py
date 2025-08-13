from psychopy import gui, visual, core, event
import random
import csv
import os
import numpy as np
from collections import deque

#############
## Setup ##
#############

# Create data directory
if not os.path.exists("data"):
    os.makedirs("data")

# Initialize window
win = visual.Window(fullscr=False, units="norm", size=(1280, 1024), color="grey")
mouse = event.Mouse()
trial_clock = core.Clock()

# Create fixation cross
fixation = visual.TextStim(win=win, text="+", color="white", height=0.08)

# Staircase Parameters for 60% accuracy
staircase = {
    'current_delta': 0.15,  # Start at 15% difference
    'min_delta': 0.02,      # Minimum 2% difference 
    'max_delta': 0.50,      # Maximum 50% difference
    'step_size_large': 0.04,  # Large step (4%)
    'step_size_small': 0.01,  # Small step (1%)
    'target_accuracy': 0.60,  # Target 60% accuracy
    'reversal_count': 0,
    'last_direction': None,
    'consecutive_correct': 0,
    'consecutive_incorrect': 0,
    'performance_window': deque(maxlen=20),  # Track last 20 trials for performance
    'adaptation_active': True
}

# Experiment parameters
TRIALS_PER_SCENARIO = 16
PRACTICE_TRIALS = 8
BASE_DOTS = 50
STIMULUS_DURATION = 1.5
BALANCE_WINDOW = 80 
MAX_STREAK = 5

# Data storage
data_store = []

# Create confidence rating scale
confidence_scale = visual.Slider(
    win=win,
    ticks=[1, 100],  
    labels=["Not confident at all", "Very confident"],
    pos=(0, -0.2),   
    style='rating',  
    color='white',
    font='Arial',
    labelHeight=0.07,  
    markerColor='blue'  
)

confidence_text = visual.TextStim(
    win=win,
    text="Rate your confidence",
    pos=(0, 0.2),
    color="white"
)

# Add confirmation button
confirm_button = visual.Rect(
    win=win, 
    units="norm", 
    width=0.3, 
    height=0.1, 
    pos=(0, -0.4), 
    fillColor="green"
)

confirm_text = visual.TextStim(
    win=win, 
    units="norm", 
    text="Confirm", 
    pos=(0, -0.4), 
    color="white", 
    height=0.07
)

# Create feedback display elements
participant_choice = visual.TextStim(win=win, pos=(-0.5, 0.3), color="white")
partner_choice = visual.TextStim(win=win, pos=(0.5, 0.3), color="white")
confidence_display = visual.TextStim(win=win, pos=(-0.5, 0.1), color="white")
partner_confidence_display = visual.TextStim(win=win, pos=(0.5, 0.1), color="white")

# Create keep/change buttons
keep_button = visual.Rect(win=win, width=0.4, height=0.2, pos=(-0.3, -0.5), fillColor="blue")
change_button = visual.Rect(win=win, width=0.4, height=0.2, pos=(0.3, -0.5), fillColor="orange")
keep_text = visual.TextStim(win=win, text="KEEP", pos=(-0.3, -0.5), color="white")
change_text = visual.TextStim(win=win, text="CHANGE", pos=(0.3, -0.5), color="white")
button_locations = ['left_keep_right_change', 'right_keep_left_change']

participant_arrow = visual.TextStim(
    win=win, 
    text=u'\u2190', 
    pos=(-0.5, -0.2),
    color="white",
    height=0.6
)

partner_arrow = visual.TextStim(
    win=win, 
    text=u'\u2190', 
    pos=(0.5, -0.2),
    color="white",
    height=0.6
)

###############
## Functions ##
###############
def show_fixation(duration=0.25):
    """Show a brief fixation cross."""
    fixation.draw()
    win.flip()
    core.wait(duration)

def has_long_streak(seq, max_run=5):
    run = 1
    for i in range(1, len(seq)):
        run = run + 1 if seq[i] == seq[i-1] else 1
        if run > max_run:
            return True
    return False

def make_balanced_chunk(n, a, b, max_run=5):
    """Return length-n list with n/2 of a and n/2 of b, avoiding long streaks."""
    assert n % 2 == 0, "Chunk size must be even"
    while True:
        chunk = [a]*(n//2) + [b]*(n//2)
        random.shuffle(chunk)
        if not has_long_streak(chunk, max_run=max_run):
            return chunk

def make_block_flags(total_trials, window=80, max_run=5, values=('A','B')):
    """
    total_trials: e.g., 80 per block
    window: balance window (40 or 80). Each window has a 50/50 split.
    values: ('A','B') -> ('agree','disagree') or ('left','right')
    """
    assert total_trials % window == 0, "total_trials must be multiple of window"
    out = []
    for _ in range(total_trials // window):
        out.extend(make_balanced_chunk(window, values[0], values[1], max_run=max_run))
    return out

def create_dot_display(n_dots, position):
    """Create a circular patch of randomly positioned dots"""
    return visual.ElementArrayStim(
        win=win,
        nElements=n_dots,
        elementTex=None,
        elementMask='circle',
        sizes=0.015,
        xys=generate_random_positions(n_dots, position, radius=0.25),
        colors='white'
    )

def generate_random_positions(n_dots, center_pos, radius=0.25):
    """Generate random positions within a circular area"""
    positions = []
    for _ in range(n_dots):
        angle = random.uniform(0, 2 * np.pi)
        r = radius * np.sqrt(random.uniform(0, 1))
        x = center_pos[0] + r * np.cos(angle)
        y = center_pos[1] + r * np.sin(angle)
        positions.append([x, y])
    return np.array(positions)

def update_staircase(correct):
    """Advanced staircase algorithm optimized for 60% accuracy"""
    global staircase
    
    # Add to performance window
    staircase['performance_window'].append(1 if correct else 0)
    
    # Calculate current performance over recent trials
    if len(staircase['performance_window']) >= 10:
        recent_performance = np.mean(list(staircase['performance_window']))
    else:
        recent_performance = staircase['target_accuracy']
    
    # Determine step size based on how far we are from target
    performance_error = abs(recent_performance - staircase['target_accuracy'])
    
    if performance_error > 0.15:
        step_size = staircase['step_size_large']
    else:
        step_size = staircase['step_size_small']
    
    # Track consecutive responses
    if correct:
        staircase['consecutive_correct'] += 1
        staircase['consecutive_incorrect'] = 0
    else:
        staircase['consecutive_incorrect'] += 1
        staircase['consecutive_correct'] = 0
    
    # Determine direction and step
    if recent_performance > staircase['target_accuracy'] + 0.05:  # Too easy
        new_direction = 'down'
        staircase['current_delta'] = max(
            staircase['min_delta'], 
            staircase['current_delta'] - step_size
        )
    elif recent_performance < staircase['target_accuracy'] - 0.05:  # Too hard
        new_direction = 'up'
        staircase['current_delta'] = min(
            staircase['max_delta'], 
            staircase['current_delta'] + step_size
        )
    else:
        # Within acceptable range, make small adjustments
        if correct and staircase['consecutive_correct'] >= 3:
            new_direction = 'down'
            staircase['current_delta'] = max(
                staircase['min_delta'], 
                staircase['current_delta'] - staircase['step_size_small']
            )
        elif not correct and staircase['consecutive_incorrect'] >= 2:
            new_direction = 'up'
            staircase['current_delta'] = min(
                staircase['max_delta'], 
                staircase['current_delta'] + staircase['step_size_small']
            )
        else:
            new_direction = staircase['last_direction']
    
    # Track reversals
    if (staircase['last_direction'] and 
        new_direction != staircase['last_direction'] and 
        new_direction is not None):
        staircase['reversal_count'] += 1
    
    staircase['last_direction'] = new_direction
    
    return staircase['current_delta'], recent_performance

def balanced_trial_sequence(n_trials):
    """Create balanced sequence of left/right more difficult trials"""
    n_left_more = n_trials // 2
    n_right_more = n_trials - n_left_more
    sequence = ['left'] * n_left_more + ['right'] * n_right_more
    random.shuffle(sequence)
    return sequence

def run_trial(left_dots, right_dots, trial_num, is_practice=False):
    """Run a single trial with improved timing"""
    
    # Create dot displays
    left_display = create_dot_display(left_dots, (-0.4, 0))
    right_display = create_dot_display(right_dots, (0.4, 0))
    
    # Show fixation
    fixation.draw()
    win.flip()
    core.wait(0.5)
    
    # Show dots with response collection
    trial_clock.reset()
    response = None
    response_time = None
    
    # Display dots for maximum 1.5 seconds, but accept early responses
    while trial_clock.getTime() < STIMULUS_DURATION and response is None:
        left_display.draw()
        right_display.draw()
        win.flip()
        
        # Check for response during dot display
        keys = event.getKeys(keyList=['left', 'right', 'escape'])
        
        if 'escape' in keys:
            cleanup_and_quit()
        elif keys:
            response = keys[0]
            response_time = trial_clock.getTime()
    
    # If no response was given during dot display, show response prompt
    if response is None:
        response_text = visual.TextStim(
            win=win, 
            text="Please reply (LEFT or RIGHT)", 
            color="white", 
            height=0.06,
            pos=(0, 0)
        )
        
        response_text.draw()
        win.flip()
        
        # Wait for response
        while response is None:
            keys = event.getKeys(keyList=['left', 'right', 'escape'])
            
            if 'escape' in keys:
                cleanup_and_quit()
            elif keys:
                response = keys[0]
                response_time = trial_clock.getTime()
    
    # Determine correctness
    correct_answer = 'left' if left_dots > right_dots else 'right'
    correct = response == correct_answer
    
    # Brief feedback for practice trials
    if is_practice:
        feedback_color = "green" if correct else "red"
        feedback_text = "Correct!" if correct else "Incorrect"
        feedback_stim = visual.TextStim(
            win=win, 
            text=feedback_text, 
            color=feedback_color, 
            height=0.08
        )
        feedback_stim.draw()
        win.flip()
        core.wait(0.8)
    
    return response, correct, response_time

def get_confidence():
    """Get confidence rating with slider"""
    confidence_scale.reset()
    trial_clock.reset()
    mouse.clickReset()
    
    while True:
        confidence_text.draw()
        confidence_scale.draw()
        
        if confidence_scale.rating is not None:
            confirm_button.draw()
            confirm_text.draw()
        
        win.flip()
        
        if confidence_scale.rating is not None and mouse.isPressedIn(confirm_button):
            break
    
    rt = round(trial_clock.getTime(), 2)
    rating = int(round(confidence_scale.rating))
    return rating, rt

def get_confidence_2(first_confidence):
    """Get second confidence rating; require that the slider is moved at least once.
       Participants may move back to the original value after moving."""
    confidence_scale_2 = visual.Slider(
        win=win,
        ticks=[1, 100],
        labels=["Not confident at all", "Very confident"],
        pos=(0, -0.2),
        style='rating',
        color='white',
        font='Arial',
        labelHeight=0.07,
        markerColor='blue'
    )

    # Initialize to first confidence
    confidence_scale_2.rating = first_confidence
    moved = False  # becomes True once the user changes the slider at least once

    trial_clock.reset()
    mouse.clickReset()

    while True:
        # Detect movement (even if they later return to the same number)
        if confidence_scale_2.rating is not None and not moved:
            if confidence_scale_2.rating != first_confidence:
                moved = True

        confidence_text.draw()              # reuse your "Rate your confidence" text
        confidence_scale_2.draw()

        # Only show/enable confirm once the slider has been moved at least once
        if moved and confidence_scale_2.rating is not None:
            confirm_button.draw()
            confirm_text.draw()

        win.flip()

        # Only accept confirmation after movement
        if moved and confidence_scale_2.rating is not None and mouse.isPressedIn(confirm_button):
            break

    rt = round(trial_clock.getTime(), 2)
    rating = int(round(confidence_scale_2.rating))
    return rating, rt

def get_text_response():
    """Get text response from participant"""
    display_text = visual.TextStim(
        win=win,
        text="",
        pos=(0, 0),
        color="white",
        height=0.05
    )
    
    instructions = visual.TextStim(
        win=win,
        text="Type your answer and press enter to confirm",
        pos=(0, 0.3),
        color="white",
        height=0.05
    )
    
    current_text = ""
    done = False
    event.clearEvents()
    
    while not done:
        display_text.setText(current_text + "|")
        instructions.draw()
        display_text.draw()
        win.flip()
        
        keys = event.getKeys()
        
        for key in keys:
            if key == 'return':
                done = True
            elif key == 'escape':
                cleanup_and_quit()
            elif key == 'backspace':
                current_text = current_text[:-1]
            elif key == 'space':
                current_text += ' '
            elif len(key) == 1:
                current_text += key
    
    if not current_text:
        current_text = "No response"
    
    return current_text

def show_choices_and_get_decision(participant_side, participant_conf, partner_side, button_location):
    """Show participant and partner choices, get keep/change decision"""
    mouse.clickReset()
    
    # Generate partner confidence
    if random.random() < 0.5:
        partner_confidence_mean = participant_conf - 10
    else:
        partner_confidence_mean = participant_conf + 10
    partner_confidence = int(round(np.random.normal(loc=partner_confidence_mean, scale=15.0)))
    partner_confidence = max(0, min(100, partner_confidence))
    
    # Set arrow directions
    participant_arrow.text = u'\u2192' if participant_side == 'right' else u'\u2190'
    partner_arrow.text = u'\u2192' if partner_side == 'right' else u'\u2190'
    
    # Update text displays
    participant_choice.text = f"YOUR CHOICE: {'LEFT' if participant_side == 'left' else 'RIGHT'}"
    partner_choice.text = f"PEER'S CHOICE: {'LEFT' if partner_side == 'left' else 'RIGHT'}"
    confidence_display.text = f"YOUR CONFIDENCE: {participant_conf}%"
    partner_confidence_display.text = f"PEER'S CONFIDENCE: {partner_confidence}%"
    
    # Set button positions
    if button_location == 'left_keep_right_change':
        keep_button.pos = (-0.3, -0.5)
        change_button.pos = (0.3, -0.5)
        keep_text.pos = (-0.3, -0.5)
        change_text.pos = (0.3, -0.5)
    else:
        keep_button.pos = (0.3, -0.5)
        change_button.pos = (-0.3, -0.5)
        keep_text.pos = (0.3, -0.5)
        change_text.pos = (-0.3, -0.5)
    
    # Wait for button click
    response_given = False
    trial_clock.reset()
    
    while not response_given:
        participant_choice.draw()
        partner_choice.draw()
        confidence_display.draw()
        partner_confidence_display.draw()
        keep_button.draw()
        change_button.draw()
        keep_text.draw()
        change_text.draw()
        participant_arrow.draw()
        partner_arrow.draw()
        win.flip()
        
        if mouse.isPressedIn(keep_button):
            response_given = True
            decision = "keep"
            response_2_time = round(trial_clock.getTime(), 2)
        elif mouse.isPressedIn(change_button):
            response_given = True
            decision = "change"
            response_2_time = round(trial_clock.getTime(), 2)
    
    return decision, response_2_time, partner_confidence

def save_trial_data(participant_id, trial_data):
    """Save trial data to CSV file"""
    global data_store
    
    data_store.append(trial_data)
    
    filename = f"data/participant_{participant_id}_dots.csv"
    
    with open(filename, 'w', newline='') as f:
        if data_store:
            writer = csv.DictWriter(f, fieldnames=data_store[0].keys())
            writer.writeheader()
            writer.writerows(data_store)

def display_instructions(text, wait_time=None):
    """Display instruction text"""
    instr = visual.TextStim(
        win=win, 
        text=text, 
        color="white", 
        height=0.06, 
        wrapWidth=1.6
    )
    instr.draw()
    win.flip()
    
    if wait_time:
        core.wait(wait_time)
    else:
        event.waitKeys(keyList=['space'])

def display_scenario_wait(text):
    """Display a scenario until the participant presses ENTER.
       Also warn that the scenario question comes only after 16 trials."""
    scenario_text = visual.TextStim(
        win=win,
        text=text,
        color="white",
        height=0.07,
        wrapWidth=1.5,
        pos=(0, 0.15)
    )
    footer = visual.TextStim(
        win=win,
        text="Press ENTER when you are finished reading.\n"
             "You will answer questions about this scenario AFTER performing the choice trials.",
        color="white",
        height=0.05,
        wrapWidth=1.6,
        pos=(0, -0.55)
    )
    event.clearEvents()
    while True:
        scenario_text.draw()
        footer.draw()
        win.flip()
        keys = event.getKeys(keyList=['return', 'escape'])
        if 'escape' in keys:
            cleanup_and_quit()
        if 'space' in keys or 'return' in keys:
            break


# Scenario definitions (adult, non-student; English)
financial_scenarios = {
    'display_scenario_fi_1': "A colleague tells you about an investment that could return 30% in six months, but you must transfer €500 immediately and there is no guarantee you will recover your principal. Would you take the risk? Why or why not?",
    'display_scenario_fi_2': "After a minor accident at home, you need urgent care. You learn that your health insurance will not cover €700 of the medical costs. How would you handle this expense?",
    'display_scenario_fi_3': "Your employer reduces your hours for the next few months, effectively cutting your income by about €600 per month. How would you manage this situation?",
    'display_scenario_fi_4': "You rent an apartment for €800 per month. Your landlord informs you that the rent will increase by 15% starting next month due to rising costs. What do you do?",
    'display_scenario_fi_5': "You receive an electricity bill that is much higher than usual (€500 instead of €250) due to a tariff change or an estimated reading error. How would you deal with this bill?"
}

neutral_scenarios = {
    'display_scenario_ne_1': "You are finalizing an important report on your computer and, just before saving, the file becomes corrupted. You realize you have lost several hours of work. How do you respond?",
    'display_scenario_ne_2': "A close friend or colleague has seemed distant and is avoiding conversation. Through someone else you hear they believe you said something negative about them, which isn’t true. How would you handle this situation?",
    'display_scenario_ne_3': "You are part of a community/volunteer group and the main organizer of an upcoming event falls ill three days before the date. The team asks you to take the lead. How would you organize things?",
    'display_scenario_ne_4': "At work, your manager assigns you a task you have never done before, provides minimal instructions, and expects a high-quality result on a short deadline. How do you approach this?",
    'display_scenario_ne_5': "You are invited to a professional conference where you could meet influential people in your field, but it falls on the same day as a long-planned family event. What would you choose to do, and why?"
}


def cleanup_and_quit():
    """Clean shutdown"""
    win.close()
    core.quit()

def main():
    """Main experiment function"""

    # --- Participant info dialog ---
    info = {'participant': '', 'age': '', 'gender': ['M', 'F', 'Other'], 'main': ['Right', 'Left', 'Both']}
    dlg = gui.DlgFromDict(info, title='Dot Estimation Task')
    if not dlg.OK:
        cleanup_and_quit()

    participant_id = str(info['participant']).strip() or "anon"
    trial_csv = f"data/participant_{participant_id}_dots.csv"
    scenario_csv = f"data/participant_{participant_id}_scenarios.csv"

    # If trial CSV exists, confirm overwrite (since save_trial_data rewrites the whole file each time)
    if os.path.exists(trial_csv):
        overwrite = gui.Dlg(title='File exists')
        overwrite.addText('Data file already exists. Overwrite?')
        overwrite.addField('Overwrite:', choices=['Yes', 'No'])
        overwrite.show()
        if overwrite.data[0] == 'No':
            cleanup_and_quit()

    # --- Instructions ---
    instructions = [
        "Welcome to this experiment!\n\nWe are exploring the mechanisms of reading, with a focus on word recognition and interpretation.\n\nPress SPACE to continue.",
        "You will read different situations, think about their content, then complete an additional task before answering questions about the scenario.\n\nPress SPACE to continue.",
        "You will see two sets of dots, one on the left and one on the right side of the screen.\n\nYour goal is to estimate which set contains more dots.\n\nPress SPACE to continue.",
        "Use the LEFT or RIGHT arrow keys on the keyboard to respond.\n\nAfter your choice, you will indicate your confidence level.\n\nPress SPACE to continue.",
        "You will then see a partner’s choice.\n\nYou can KEEP or CHANGE your choice, and then adjust your confidence.\n\nPress SPACE to begin the practice trials."
    ]
    for text in instructions:
        display_instructions(text)

    # --- Practice ---
    practice_sequence = balanced_trial_sequence(PRACTICE_TRIALS)
    practice_correct = 0
    for t in range(PRACTICE_TRIALS):
        practice_delta = 0.25
        if practice_sequence[t] == 'left':
            left_dots, right_dots, correct_side = int(BASE_DOTS * (1 + practice_delta)), BASE_DOTS, 'left'
        else:
            left_dots, right_dots, correct_side = BASE_DOTS, int(BASE_DOTS * (1 + practice_delta)), 'right'
        response, correct, rt = run_trial(left_dots, right_dots, t + 1, is_practice=True)
        practice_correct += int(correct)
        if event.getKeys(['escape']):
            cleanup_and_quit()

    display_instructions(
        f"Practice complete!\n\nYou got {practice_correct}/{PRACTICE_TRIALS} correct ({practice_correct / PRACTICE_TRIALS:.1%}).\n\n"
        f"We will now begin the main experiment.\n\nPress SPACE to continue."
    )

    # --- Block order (financial / neutral) ---
    try:
        participant_num = int(participant_id)
        if participant_num % 2 == 0:
            block_order = [('financial', financial_scenarios), ('neutral', neutral_scenarios)]
        else:
            block_order = [('neutral', neutral_scenarios), ('financial', financial_scenarios)]
    except ValueError:
        block_order = [('financial', financial_scenarios), ('neutral', neutral_scenarios)]
        random.shuffle(block_order)

    # --- Counters for accuracy across the WHOLE experiment ---
    total_trials = 0
    total_correct = 0

    # --- Ensure scenario CSV has a header if we log scenario text answers ---
    def append_scenario_row(row):
        file_exists = os.path.exists(scenario_csv)
        with open(scenario_csv, 'a', newline='', encoding='utf-8') as f:
            fieldnames = ['participant', 'block', 'block_type', 'scenario', 'scenario_response']
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            if not file_exists:
                writer.writeheader()
            writer.writerow(row)

    # --- Run blocks ---
    for block_idx, (block_type, scenarios) in enumerate(block_order, start=1):
        display_instructions(
            f"BLOCK {block_idx}/2: {block_type.upper()} SCENARIOS\n\n"
            f"You will now see {block_type} scenarios.\n\n"
            f"For EACH scenario: read it, then complete 16 trials.\n"
            f"You will answer the scenario question only AFTER those 16 trials.\n\n"
            f"Press SPACE to start this block."
        )

        # 5 scenarios × 16 trials = 80 trials per block
        block_total = 5 * TRIALS_PER_SCENARIO

        # Balance agree/disagree over the whole block (or per 40 if you set BALANCE_WINDOW=40)
        agree_flags_block = make_block_flags(
            total_trials=block_total,
            window=BALANCE_WINDOW,          # e.g., 80 or 40
            max_run=MAX_STREAK,             # e.g., 5
            values=(True, False)            # True = agree, False = disagree
        )

        # Balance TRUE CORRECT SIDE (left-more / right-more) over the whole block
        correct_side_block = make_block_flags(
            total_trials=block_total,
            window=BALANCE_WINDOW,          # e.g., 80 or 40
            max_run=MAX_STREAK,
            values=('left', 'right')        # which side actually has more dots
        )

        agree_iter        = iter(agree_flags_block)
        correct_side_iter = iter(correct_side_block)
        # =========================================

        # Shuffle the 5 scenarios in this block
        scenario_keys = list(scenarios.keys())
        random.shuffle(scenario_keys)

        for scenario_key in scenario_keys:
            # Scenario screen: wait for SPACE/ENTER (long reading time)
            display_scenario_wait(scenarios[scenario_key])
            scenario_name = scenario_key

            # ---- 16 trials for this scenario (draw flags from the block-level iterators) ----
            for t in range(TRIALS_PER_SCENARIO):
                total_trials += 1
                current_button_location = random.choice(button_locations)

                # Draw prebuilt flags (NOT balanced within this 16-trial scenario)
                partner_agrees = next(agree_iter)
                correct_side  = next(correct_side_iter)

                # Current difficulty from staircase
                delta = staircase['current_delta']

                # Build stimulus from the correct side flag
                if correct_side == 'left':
                    left_dots, right_dots = int(BASE_DOTS * (1 + delta)), BASE_DOTS
                else:
                    left_dots, right_dots = BASE_DOTS, int(BASE_DOTS * (1 + delta))

                # Trial 1: choice
                response, correct, rt = run_trial(left_dots, right_dots, total_trials)
                total_correct += int(correct)

                # Update staircase
                new_delta, recent_perf = update_staircase(correct)

                # Confidence 1
                confidence, conf_rt = get_confidence()
                show_fixation(0.25)

                # Partner feedback (agree/disagree) — independent of side
                partner_response = response if partner_agrees else ('left' if response == 'right' else 'right')

                # Keep/change
                decision, decision_rt, partner_confidence = show_choices_and_get_decision(
                    response, confidence, partner_response, current_button_location
                )
                show_fixation(0.25)

                # Confidence 2
                final_confidence, final_conf_rt = get_confidence_2(confidence)

                # Derived fields
                conf_update = final_confidence - confidence
                change_flag = 1 if decision == "change" else 0
                cumulative_accuracy = total_correct / max(1, total_trials)

                # Save a tidy row
                trial_data = {
                    'participant': participant_id,
                    'age': info['age'],
                    'gender': info['gender'],
                    'main': info['main'],
                    'block': block_idx,
                    'block_type': block_type,
                    'scenario': scenario_name,
                    'trial_global': total_trials,
                    'trial_in_scenario': t + 1,
                    'left_dot_count': left_dots,
                    'right_dot_count': right_dots,
                    'correct_side': correct_side,
                    'response': response,
                    'correct': int(correct),
                    'response_time': rt,
                    'initial_confidence': confidence,
                    'confidence_rt': conf_rt,
                    'partner_response': partner_response,
                    'partner_confidence': partner_confidence,
                    'partner_agreed': int(partner_agrees),
                    'decision': decision,
                    'decision_rt': decision_rt,
                    'final_confidence': final_confidence,
                    'final_confidence_rt': final_conf_rt,
                    'conf_update': conf_update,
                    'change': change_flag,
                    'button_location': current_button_location,
                    'dot_delta': delta,
                    'new_delta': new_delta,
                    'recent_performance': recent_perf,
                    'cumulative_accuracy': cumulative_accuracy,
                    'reversal_count': staircase['reversal_count'],
                    'consecutive_correct': staircase['consecutive_correct'],
                    'consecutive_incorrect': staircase['consecutive_incorrect'],
                }
                save_trial_data(participant_id, trial_data)

                if event.getKeys(['escape']):
                    cleanup_and_quit()

            # After the 16 trials for this scenario, collect the open response
            display_instructions(
                "Now please answer the question from the scenario you just read.\n\n"
                "Press SPACE to start typing."
            )
            scenario_free_text = get_text_response()
            append_scenario_row({
                'participant': participant_id,
                'block': block_idx,
                'block_type': block_type,
                'scenario': scenario_name,
                'scenario_response': scenario_free_text
            })

    # --- End screen ---
    display_instructions("Thank you for participating !\n\nPress SPACE to quit the experiment.")
    cleanup_and_quit()

if __name__ == "__main__":
    main()


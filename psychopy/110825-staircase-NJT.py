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
    'current_delta': 0.15,  # Start at 15% difference (easier starting point)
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
TOTAL_TRIALS = 160
PRACTICE_TRIALS = 15
BASE_DOTS = 50  # Base number of dots
STIMULUS_DURATION = 1.5  # Fixed duration for consistency

# Data storage
data_store = []

###############
## Functions ##
###############

def create_dot_display(n_dots, position):
    """Create a circular patch of randomly positioned dots"""
    return visual.ElementArrayStim(
        win=win,
        nElements=n_dots,
        elementTex=None,
        elementMask='circle',
        sizes=0.015,  # Small dot size
        xys=generate_random_positions(n_dots, position, radius=0.25),
        colors='white'
    )

def generate_random_positions(n_dots, center_pos, radius=0.25):
    """Generate random positions within a circular area"""
    positions = []
    for _ in range(n_dots):
        # Generate random angle and radius
        angle = random.uniform(0, 2 * np.pi)
        r = radius * np.sqrt(random.uniform(0, 1))  # Uniform distribution in circle
        
        # Convert to cartesian coordinates
        x = center_pos[0] + r * np.cos(angle)
        y = center_pos[1] + r * np.sin(angle)
        positions.append([x, y])
    
    return np.array(positions)

def update_staircase(correct):
    """
    Advanced staircase algorithm optimized for 60% accuracy
    Uses different step sizes and rules based on performance
    """
    global staircase
    
    # Add to performance window
    staircase['performance_window'].append(1 if correct else 0)
    
    # Calculate current performance over recent trials
    if len(staircase['performance_window']) >= 10:
        recent_performance = np.mean(list(staircase['performance_window']))
    else:
        recent_performance = staircase['target_accuracy']  # Assume target initially
    
    # Determine step size based on how far we are from target
    performance_error = abs(recent_performance - staircase['target_accuracy'])
    
    if performance_error > 0.15:  # Far from target
        step_size = staircase['step_size_large']
    else:  # Close to target
        step_size = staircase['step_size_small']
    
    # Track consecutive responses for stability
    if correct:
        staircase['consecutive_correct'] += 1
        staircase['consecutive_incorrect'] = 0
    else:
        staircase['consecutive_incorrect'] += 1
        staircase['consecutive_correct'] = 0
    
    # Determine direction and step
    if recent_performance > staircase['target_accuracy'] + 0.05:  # Too easy
        # Make harder (reduce delta)
        new_direction = 'down'
        staircase['current_delta'] = max(
            staircase['min_delta'], 
            staircase['current_delta'] - step_size
        )
    elif recent_performance < staircase['target_accuracy'] - 0.05:  # Too hard
        # Make easier (increase delta)
        new_direction = 'up'
        staircase['current_delta'] = min(
            staircase['max_delta'], 
            staircase['current_delta'] + step_size
        )
    else:
        # Within acceptable range, make small adjustments based on current trial
        if correct and staircase['consecutive_correct'] >= 3:
            # Multiple correct in a row, make slightly harder
            new_direction = 'down'
            staircase['current_delta'] = max(
                staircase['min_delta'], 
                staircase['current_delta'] - staircase['step_size_small']
            )
        elif not correct and staircase['consecutive_incorrect'] >= 2:
            # Multiple incorrect in a row, make slightly easier
            new_direction = 'up'
            staircase['current_delta'] = min(
                staircase['max_delta'], 
                staircase['current_delta'] + staircase['step_size_small']
            )
        else:
            new_direction = staircase['last_direction']  # No change
    
    # Track reversals for convergence assessment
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
    """Run a single trial and return results"""
    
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
            text="Which side had MORE dots?\n\nPress LEFT or RIGHT arrow", 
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

def save_trial_data(participant_id, trial_num, trial_data):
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

def cleanup_and_quit():
    """Clean shutdown"""
    win.close()
    core.quit()

def main():
    """Main experiment function"""
    
    # Get participant info
    info = {'participant_id': '', 'age': '', 'gender': ['M', 'F', 'Other']}
    dlg = gui.DlgFromDict(info, title='Dot Estimation Task')
    
    if not dlg.OK:
        cleanup_and_quit()
    
    participant_id = info['participant_id']
    
    # Check for existing data
    filename = f"data/participant_{participant_id}_dots.csv"
    if os.path.exists(filename):
        overwrite = gui.Dlg(title='File exists')
        overwrite.addText('Data file already exists. Overwrite?')
        overwrite.addField('Overwrite:', choices=['Yes', 'No'])
        overwrite.show()
        if overwrite.data[0] == 'No':
            cleanup_and_quit()
    
    # Instructions
    instructions = [
        "Welcome to the Dot Estimation Task!\n\nPress SPACE to continue.",
        
        "In this task, you will see two patches of dots:\none on the left and one on the right.\n\nPress SPACE to continue.",
        
        "Your job is to decide which patch contains MORE dots.\n\nPress the LEFT or RIGHT arrow key to respond.\n\nPress SPACE to continue.",
        
        "Try to be as accurate as possible.\n\nWe'll start with some practice trials.\n\nPress SPACE to begin practice."
    ]
    
    for instruction in instructions:
        display_instructions(instruction)
    
    # Practice trials
    practice_sequence = balanced_trial_sequence(PRACTICE_TRIALS)
    practice_correct = 0
    
    for trial in range(PRACTICE_TRIALS):
        # Use fixed difficulty for practice
        practice_delta = 0.25  # 25% difference
        
        if practice_sequence[trial] == 'left':
            left_dots = int(BASE_DOTS * (1 + practice_delta))
            right_dots = BASE_DOTS
        else:
            left_dots = BASE_DOTS
            right_dots = int(BASE_DOTS * (1 + practice_delta))
        
        response, correct, rt = run_trial(left_dots, right_dots, trial + 1, is_practice=True)
        
        if correct:
            practice_correct += 1
        
        # Check for quit
        if event.getKeys(['escape']):
            cleanup_and_quit()
    
    # Practice summary
    practice_acc = practice_correct / PRACTICE_TRIALS
    display_instructions(
        f"Practice complete!\n\nYou got {practice_correct}/{PRACTICE_TRIALS} correct ({practice_acc:.1%})\n\n"
        f"Now we'll begin the main experiment.\n\nThe difficulty will adapt to maintain moderate challenge.\n\n"
        f"Press SPACE to start the main experiment.",
    )
    
    # Main experiment
    main_sequence = balanced_trial_sequence(TOTAL_TRIALS)
    total_correct = 0
    
    for trial in range(TOTAL_TRIALS):
        # Calculate dot numbers based on current staircase
        delta = staircase['current_delta']
        
        if main_sequence[trial] == 'left':
            left_dots = int(BASE_DOTS * (1 + delta))
            right_dots = BASE_DOTS
            correct_side = 'left'
        else:
            left_dots = BASE_DOTS
            right_dots = int(BASE_DOTS * (1 + delta))
            correct_side = 'right'
        
        # Run trial
        response, correct, rt = run_trial(left_dots, right_dots, trial + 1)
        
        if correct:
            total_correct += 1
        
        # Update staircase
        new_delta, recent_performance = update_staircase(correct)
        
        # Save trial data
        trial_data = {
            'participant_id': participant_id,
            'trial': trial + 1,
            'left_dots': left_dots,
            'right_dots': right_dots,
            'correct_side': correct_side,
            'response': response,
            'correct': correct,
            'response_time': rt,
            'dot_delta': delta,
            'new_delta': new_delta,
            'recent_performance': recent_performance,
            'cumulative_accuracy': total_correct / (trial + 1),
            'reversal_count': staircase['reversal_count'],
            'consecutive_correct': staircase['consecutive_correct'],
            'consecutive_incorrect': staircase['consecutive_incorrect']
        }
        
        save_trial_data(participant_id, trial + 1, trial_data)
        
        # Progress update every 40 trials
        if (trial + 1) % 40 == 0:
            current_acc = total_correct / (trial + 1)
            display_instructions(
                f"Progress: {trial + 1}/{TOTAL_TRIALS} trials completed\n\n"
                f"Current accuracy: {current_acc:.1%}\n\n"
                f"Press SPACE to continue.",
            )
        
        # Check for quit
        if event.getKeys(['escape']):
            cleanup_and_quit()
    
    # Final results
    final_accuracy = total_correct / TOTAL_TRIALS
    final_delta = staircase['current_delta']
    
    display_instructions(
        f"Experiment Complete!\n\n"
        f"Final accuracy: {final_accuracy:.1%}\n"
        f"Final difficulty level: {final_delta:.2%} difference\n"
        f"Total reversals: {staircase['reversal_count']}\n\n"
        f"Thank you for participating!\n\n"
        f"Press SPACE to finish.",
    )
    
    # Cleanup
    cleanup_and_quit()

if __name__ == "__main__":
    main()
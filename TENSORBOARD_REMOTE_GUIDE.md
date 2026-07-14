# Remote TensorBoard Access Guide

## Quick Start (Choose Your Method)

### Method 1: VS Code Remote SSH (Easiest) ⭐
If you're using VS Code with Remote SSH extension:

1. Connect to the server in VS Code
2. Open terminal in VS Code
3. Run:
   ```bash
   ./launch_tensorboard.sh
   ```
4. VS Code will show a popup: "Open in Browser" - click it!
5. Done! TensorBoard opens automatically

---

### Method 2: Manual SSH Tunnel (Works Everywhere)

#### Step 1: Start TensorBoard on remote server
```bash
# SSH into server
ssh your_username@remote.server.address

# Activate environment and start TensorBoard
source gym/bin/activate
./launch_tensorboard.sh
```

#### Step 2: Create SSH tunnel (from your LOCAL machine)
Open a **new terminal** on your local computer:
```bash
ssh -L 6006:localhost:6006 your_username@remote.server.address
```

#### Step 3: Open browser
```
http://localhost:6006
```

---

### Method 3: One-Liner SSH Tunnel

From your local machine:
```bash
ssh -L 6006:localhost:6006 your_username@remote.server.address
```

Then on the remote server:
```bash
source gym/bin/activate
tensorboard --logdir=runs --host=localhost --port=6006
```

Then open `http://localhost:6006` locally.

---

## Helper Scripts

### `launch_tensorboard.sh`
Automatically finds and serves the latest run:

```bash
chmod +x launch_tensorboard.sh
./launch_tensorboard.sh
```

This will:
- Find the most recent run in `runs/`
- Start TensorBoard on port 6006
- Show you the exact SSH tunnel command to run

---

## Common Issues & Solutions

### Issue: "Address already in use"
```bash
# Kill the process using port 6006
lsof -ti:6006 | xargs kill -9

# Or use a different port
tensorboard --logdir=runs --port=6007
# Then tunnel: ssh -L 6007:localhost:6007 ...
```

### Issue: Can't access localhost:6006
Make sure you created the SSH tunnel from your **local** machine:
```bash
# On LOCAL machine (not the server!)
ssh -L 6006:localhost:6006 your_username@remote.server.address
```

### Issue: TensorBoard shows "No dashboards found"
- Wait a few seconds after starting training
- Check that runs/ directory has event files:
  ```bash
  ls -la runs/*/events.out.tfevents.*
  ```

### Issue: Old data showing up
Clear old runs:
```bash
# Delete all runs
rm -rf runs/*

# Or keep only recent ones
ls -td runs/*/ | tail -n +11 | xargs rm -rf
```

---

## Advanced: Run TensorBoard in Background

### Start background TensorBoard
```bash
source gym/bin/activate
nohup tensorboard --logdir=runs --host=localhost --port=6006 > tb.log 2>&1 &
echo $! > tb.pid
```

### Stop background TensorBoard
```bash
kill $(cat tb.pid)
rm tb.pid
```

### Check if running
```bash
ps aux | grep tensorboard
```

---

## Multiple Runs Comparison

To compare multiple training runs:

```bash
# Start TensorBoard with all runs
tensorboard --logdir=runs --host=localhost --port=6006
```

In TensorBoard UI:
- All runs appear in the left sidebar
- Click to toggle visibility
- Different colors for each run

---

## Useful Commands

### View latest run directory
```bash
ls -td runs/*/ | head -1
```

### View all runs with timestamps
```bash
ls -lth runs/
```

### Check TensorBoard logs
```bash
tail -f tb.log
```

### Find event files
```bash
find runs/ -name "events.out.tfevents.*"
```

---

## Tips for Better Monitoring

### 1. **Name your runs meaningfully**
Modify your training script to use descriptive names:
```python
writer = SummaryWriter(log_dir=f"runs/dqn_baseline_seed42")
```

### 2. **Use TensorBoard plugins**
```bash
pip install tensorboard-plugin-profile
```

### 3. **Refresh rate**
TensorBoard auto-refreshes every 30 seconds. Click the refresh button for manual update.

### 4. **Export data**
Click the download icon in TensorBoard to export data as CSV.

### 5. **Compare specific runs**
```bash
# Only show specific runs
tensorboard --logdir=runs/run1,runs/run2,runs/run3
```

---

## Example Workflow

### 1. Start training on remote server
```bash
sbatch run_slurm.sh
```

### 2. Wait for first logs (check after ~1 minute)
```bash
ls -la runs/
```

### 3. Launch TensorBoard
```bash
./launch_tensorboard.sh
```

### 4. Create SSH tunnel (from local machine)
```bash
ssh -L 6006:localhost:6006 your_username@remote.server.address
```

### 5. Open browser
```
http://localhost:6006
```

### 6. Monitor training in real-time!
- Watch loss curves
- Track episode rewards
- Compare different runs

---

## Security Notes

- SSH tunneling is secure (encrypted)
- TensorBoard binds to localhost only (not publicly accessible)
- Don't use `--host=0.0.0.0` unless necessary
- If you must expose publicly, use SSH tunnel or VPN

---

## Alternative: Copy Logs Locally

If you prefer to analyze offline:

```bash
# Copy runs to local machine
scp -r your_username@remote.server.address:/path/to/pac_man/runs ./local_runs/

# Run TensorBoard locally
tensorboard --logdir=./local_runs
```

Or sync periodically:
```bash
rsync -av your_username@remote.server.address:/path/to/pac_man/runs ./local_runs/
```

---

## Summary

**Easiest**: Use VS Code Remote SSH - it handles everything automatically

**Most flexible**: SSH tunnel + manual TensorBoard launch

**For production**: Run TensorBoard in background with nohup

**Quick command**:
```bash
# Remote: Start TensorBoard
./launch_tensorboard.sh

# Local: Create tunnel
ssh -L 6006:localhost:6006 your_username@server

# Browser: Open
http://localhost:6006
```

Happy monitoring! 📊

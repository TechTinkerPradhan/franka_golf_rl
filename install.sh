#!/bin/bash

# Franka Golf RL Installation Script
# This script helps set up the Franka Golf RL environment

echo "=========================================="
echo "Franka Golf RL Installation"
echo "=========================================="

# Check if Python is installed
if ! command -v python3 &> /dev/null; then
    echo "❌ Python 3 is not installed. Please install Python 3.8+ first."
    exit 1
fi

echo "✓ Python 3 found: $(python3 --version)"

# Check if pip is installed
if ! command -v pip3 &> /dev/null; then
    echo "❌ pip3 is not installed. Please install pip3 first."
    exit 1
fi

echo "✓ pip3 found: $(pip3 --version)"

# Create virtual environment (optional)
read -p "Do you want to create a virtual environment? (y/n): " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
    source venv/bin/activate
    echo "✓ Virtual environment created and activated"
fi

# Install SAI CLI (optional)
read -p "Do you want to install SAI CLI? (y/n): " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    echo "Installing SAI CLI..."
    
    # Check OS and install accordingly
    if [[ "$OSTYPE" == "darwin"* ]]; then
        # macOS
        if command -v brew &> /dev/null; then
            brew tap arenax-labs/tap
            brew install sai
            echo "✓ SAI CLI installed via Homebrew"
        else
            echo "❌ Homebrew not found. Please install Homebrew first:"
            echo "   /bin/bash -c \"\$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)\""
        fi
    elif [[ "$OSTYPE" == "linux-gnu"* ]]; then
        # Linux
        if command -v brew &> /dev/null; then
            brew tap arenax-labs/tap
            brew install sai
            echo "✓ SAI CLI installed via Homebrew"
        else
            echo "⚠️  Homebrew not found. SAI CLI installation skipped."
            echo "   You can install it manually or use the Python package instead."
        fi
    elif [[ "$OSTYPE" == "msys" ]] || [[ "$OSTYPE" == "cygwin" ]]; then
        # Windows
        if command -v scoop &> /dev/null; then
            scoop bucket add extras https://github.com/ArenaX-Labs/scoop-bucket.git
            scoop install sai
            echo "✓ SAI CLI installed via Scoop"
        else
            echo "❌ Scoop not found. Please install Scoop first:"
            echo "   Set-ExecutionPolicy RemoteSigned -Scope CurrentUser"
            echo "   irm get.scoop.sh | iex"
        fi
    else
        echo "⚠️  Unsupported OS. SAI CLI installation skipped."
    fi
fi

# Install Python dependencies
echo "Installing Python dependencies..."
pip3 install -r requirements.txt

if [ $? -eq 0 ]; then
    echo "✓ Python dependencies installed successfully"
else
    echo "❌ Failed to install Python dependencies"
    exit 1
fi

# Install the package in development mode
echo "Installing package in development mode..."
pip3 install -e .

if [ $? -eq 0 ]; then
    echo "✓ Package installed successfully"
else
    echo "❌ Failed to install package"
    exit 1
fi

# Create necessary directories
echo "Creating project directories..."
mkdir -p results/models results/logs logs

# Test environment
echo "Testing environment creation..."
python3 src/test_env.py

if [ $? -eq 0 ]; then
    echo "✓ Environment test passed"
else
    echo "⚠️  Environment test failed. This might be expected if SAI CLI is not installed."
fi

echo ""
echo "=========================================="
echo "Installation Complete!"
echo "=========================================="
echo ""
echo "Next steps:"
echo "1. Test the environment: python3 src/test_env.py"
echo "2. Train an agent: python3 src/train_agent.py"
echo "3. Run demo: python3 src/demo.py"
echo "4. Run experiments: python3 notebooks/experiment_script.py"
echo ""
echo "For more information, see the README.md file."
echo ""
echo "Happy golfing! 🏌️"

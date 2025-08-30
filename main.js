// SignBridge - Main JavaScript

// Global variables
let socket = null;
let isInitialized = false;

// Initialize when DOM is loaded
document.addEventListener('DOMContentLoaded', function() {
    initializeCommonFeatures();
    setupGlobalEventListeners();
});

/**
 * Initialize common features across all pages
 */
function initializeCommonFeatures() {
    // Initialize tooltips
    initializeTooltips();
    
    // Initialize socket connection if on pages that need it
    if (document.querySelector('[data-socket-enabled]')) {
        initializeSocket();
    }
    
    // Initialize models button functionality
    setupModelInitialization();
    
    // Setup navigation active states
    setupNavigationActiveStates();
    
    // Initialize any common UI components
    initializeUIComponents();
}

/**
 * Initialize Bootstrap tooltips
 */
function initializeTooltips() {
    const tooltipTriggerList = [].slice.call(document.querySelectorAll('[data-bs-toggle="tooltip"]'));
    tooltipTriggerList.map(function (tooltipTriggerEl) {
        return new bootstrap.Tooltip(tooltipTriggerEl);
    });
}

/**
 * Initialize WebSocket connection
 */
function initializeSocket() {
    if (typeof io !== 'undefined') {
        socket = io();
        
        socket.on('connect', function() {
            console.log('Connected to SignBridge server');
            updateConnectionStatus('connected');
        });
        
        socket.on('disconnect', function() {
            console.log('Disconnected from SignBridge server');
            updateConnectionStatus('disconnected');
        });
        
        socket.on('error', function(data) {
            console.error('Socket error:', data.message);
            showNotification('Connection error: ' + data.message, 'error');
        });
        
        socket.on('status', function(data) {
            console.log('Server status:', data.message);
        });
    }
}

/**
 * Setup model initialization functionality
 */
function setupModelInitialization() {
    const initializeBtn = document.getElementById('initializeModels');
    if (initializeBtn) {
        initializeBtn.addEventListener('click', initializeModels);
    }
}

/**
 * Initialize AI models
 */
async function initializeModels() {
    const btn = document.getElementById('initializeModels');
    if (!btn) return;
    
    try {
        // Show loading state
        btn.disabled = true;
        btn.innerHTML = '<i class="fas fa-spinner fa-spin"></i> Initializing...';
        
        const response = await fetch('/api/initialize-models', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            }
        });
        
        const data = await response.json();
        
        if (data.success) {
            isInitialized = true;
            showNotification('Models initialized successfully!', 'success');
            btn.innerHTML = '<i class="fas fa-check"></i> Models Ready';
            btn.classList.remove('btn-outline-light');
            btn.classList.add('btn-success');
        } else {
            showNotification('Failed to initialize models: ' + data.message, 'error');
            btn.innerHTML = '<i class="fas fa-cog"></i> Initialize Models';
        }
        
    } catch (error) {
        console.error('Error initializing models:', error);
        showNotification('Error initializing models: ' + error.message, 'error');
        btn.innerHTML = '<i class="fas fa-cog"></i> Initialize Models';
    } finally {
        btn.disabled = false;
    }
}

/**
 * Setup navigation active states
 */
function setupNavigationActiveStates() {
    const currentPath = window.location.pathname;
    const navLinks = document.querySelectorAll('.navbar-nav .nav-link');
    
    navLinks.forEach(link => {
        if (link.getAttribute('href') === currentPath) {
            link.classList.add('active');
        }
    });
}

/**
 * Initialize common UI components
 */
function initializeUIComponents() {
    // Initialize any modals
    initializeModals();
    
    // Setup form validation
    setupFormValidation();
    
    // Initialize any common animations
    initializeAnimations();
}

/**
 * Initialize Bootstrap modals
 */
function initializeModals() {
    const modals = document.querySelectorAll('.modal');
    modals.forEach(modal => {
        new bootstrap.Modal(modal);
    });
}

/**
 * Setup form validation
 */
function setupFormValidation() {
    const forms = document.querySelectorAll('.needs-validation');
    forms.forEach(form => {
        form.addEventListener('submit', function(event) {
            if (!form.checkValidity()) {
                event.preventDefault();
                event.stopPropagation();
            }
            form.classList.add('was-validated');
        });
    });
}

/**
 * Initialize animations
 */
function initializeAnimations() {
    // Add fade-in animation to cards
    const cards = document.querySelectorAll('.card, .feature-card, .step-card');
    cards.forEach((card, index) => {
        card.style.opacity = '0';
        card.style.transform = 'translateY(20px)';
        card.style.transition = 'opacity 0.5s ease, transform 0.5s ease';
        
        setTimeout(() => {
            card.style.opacity = '1';
            card.style.transform = 'translateY(0)';
        }, index * 100);
    });
}

/**
 * Setup global event listeners
 */
function setupGlobalEventListeners() {
    // Handle keyboard shortcuts
    document.addEventListener('keydown', handleKeyboardShortcuts);
    
    // Handle window resize
    window.addEventListener('resize', handleWindowResize);
    
    // Handle page visibility changes
    document.addEventListener('visibilitychange', handleVisibilityChange);
}

/**
 * Handle keyboard shortcuts
 */
function handleKeyboardShortcuts(event) {
    // Ctrl/Cmd + Enter to send message (if on conversation page)
    if ((event.ctrlKey || event.metaKey) && event.key === 'Enter') {
        const sendBtn = document.getElementById('sendMessage');
        if (sendBtn && !sendBtn.disabled) {
            sendBtn.click();
        }
    }
    
    // Escape to close modals
    if (event.key === 'Escape') {
        const openModals = document.querySelectorAll('.modal.show');
        openModals.forEach(modal => {
            const modalInstance = bootstrap.Modal.getInstance(modal);
            if (modalInstance) {
                modalInstance.hide();
            }
        });
    }
}

/**
 * Handle window resize
 */
function handleWindowResize() {
    // Adjust video feed size if needed
    const videoFeeds = document.querySelectorAll('.video-feed');
    videoFeeds.forEach(video => {
        if (video.videoWidth && video.videoHeight) {
            const aspectRatio = video.videoWidth / video.videoHeight;
            video.style.height = (video.offsetWidth / aspectRatio) + 'px';
        }
    });
}

/**
 * Handle page visibility change
 */
function handleVisibilityChange() {
    if (document.hidden) {
        // Page is hidden, pause any ongoing processes
        pauseOngoingProcesses();
    } else {
        // Page is visible again, resume processes if needed
        resumeProcesses();
    }
}

/**
 * Pause ongoing processes when page is hidden
 */
function pauseOngoingProcesses() {
    // Pause video streams
    const videos = document.querySelectorAll('video');
    videos.forEach(video => {
        if (!video.paused) {
            video.pause();
        }
    });
    
    // Pause any animations
    const animations = document.querySelectorAll('.animation-controls .btn:disabled');
    animations.forEach(btn => {
        if (btn.textContent.includes('Pause')) {
            btn.click();
        }
    });
}

/**
 * Resume processes when page becomes visible
 */
function resumeProcesses() {
    // Resume video streams if they were playing
    const videos = document.querySelectorAll('video');
    videos.forEach(video => {
        if (video.srcObject && video.paused) {
            video.play().catch(e => console.log('Could not resume video:', e));
        }
    });
}

/**
 * Update connection status
 */
function updateConnectionStatus(status) {
    const statusElements = document.querySelectorAll('.status-indicator');
    statusElements.forEach(element => {
        element.className = 'status-indicator status-' + status;
    });
    
    // Update any status text
    const statusTexts = document.querySelectorAll('[id*="statusText"], [id*="StatusText"]');
    statusTexts.forEach(element => {
        switch (status) {
            case 'connected':
                element.textContent = 'Connected';
                break;
            case 'disconnected':
                element.textContent = 'Disconnected';
                break;
            case 'processing':
                element.textContent = 'Processing...';
                break;
        }
    });
}

/**
 * Show notification
 */
function showNotification(message, type = 'info') {
    // Create notification element
    const notification = document.createElement('div');
    notification.className = `alert alert-${type} alert-dismissible fade show position-fixed`;
    notification.style.cssText = 'top: 20px; right: 20px; z-index: 9999; min-width: 300px;';
    notification.innerHTML = `
        ${message}
        <button type="button" class="btn-close" data-bs-dismiss="alert"></button>
    `;
    
    // Add to page
    document.body.appendChild(notification);
    
    // Auto-remove after 5 seconds
    setTimeout(() => {
        if (notification.parentNode) {
            notification.remove();
        }
    }, 5000);
}

/**
 * Utility function to debounce function calls
 */
function debounce(func, wait) {
    let timeout;
    return function executedFunction(...args) {
        const later = () => {
            clearTimeout(timeout);
            func(...args);
        };
        clearTimeout(timeout);
        timeout = setTimeout(later, wait);
    };
}

/**
 * Utility function to throttle function calls
 */
function throttle(func, limit) {
    let inThrottle;
    return function() {
        const args = arguments;
        const context = this;
        if (!inThrottle) {
            func.apply(context, args);
            inThrottle = true;
            setTimeout(() => inThrottle = false, limit);
        }
    };
}

/**
 * Utility function to format time
 */
function formatTime(seconds) {
    const mins = Math.floor(seconds / 60);
    const secs = seconds % 60;
    return `${mins.toString().padStart(2, '0')}:${secs.toString().padStart(2, '0')}`;
}

/**
 * Utility function to format file size
 */
function formatFileSize(bytes) {
    if (bytes === 0) return '0 Bytes';
    const k = 1024;
    const sizes = ['Bytes', 'KB', 'MB', 'GB'];
    const i = Math.floor(Math.log(bytes) / Math.log(k));
    return parseFloat((bytes / Math.pow(k, i)).toFixed(2)) + ' ' + sizes[i];
}

/**
 * Utility function to validate email
 */
function validateEmail(email) {
    const re = /^[^\s@]+@[^\s@]+\.[^\s@]+$/;
    return re.test(email);
}

/**
 * Utility function to copy text to clipboard
 */
async function copyToClipboard(text) {
    try {
        await navigator.clipboard.writeText(text);
        showNotification('Copied to clipboard!', 'success');
    } catch (err) {
        console.error('Failed to copy text: ', err);
        showNotification('Failed to copy to clipboard', 'error');
    }
}

/**
 * Utility function to download data as file
 */
function downloadAsFile(data, filename, type = 'text/plain') {
    const blob = new Blob([data], { type: type });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
}

/**
 * Utility function to get URL parameters
 */
function getUrlParameter(name) {
    const urlParams = new URLSearchParams(window.location.search);
    return urlParams.get(name);
}

/**
 * Utility function to set URL parameter
 */
function setUrlParameter(name, value) {
    const url = new URL(window.location);
    url.searchParams.set(name, value);
    window.history.replaceState({}, '', url);
}

/**
 * Utility function to remove URL parameter
 */
function removeUrlParameter(name) {
    const url = new URL(window.location);
    url.searchParams.delete(name);
    window.history.replaceState({}, '', url);
}

/**
 * Export common functions to global scope
 */
window.SignBridge = {
    showNotification,
    updateConnectionStatus,
    initializeModels,
    copyToClipboard,
    downloadAsFile,
    getUrlParameter,
    setUrlParameter,
    removeUrlParameter,
    validateEmail,
    formatTime,
    formatFileSize,
    debounce,
    throttle
};

// Export for module systems
if (typeof module !== 'undefined' && module.exports) {
    module.exports = window.SignBridge;
}

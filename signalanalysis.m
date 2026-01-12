clc; clear; close all;

%% ===============================
% 1. LOAD CSV
%% ===============================

filename = '/home/rp/Desktop/paper2IMP/data/T_1/T_11/T_117.csv';
data = readmatrix(filename);

if size(data,2) < 3
    error('CSV must contain time, RX and TX columns');
end

time = data(:,1);
time = time(3:end);
t = time - time(1);   % start from 0

dt = mean(diff(t));
fs = 1/dt;

N = length(t);

disp(['Estimated fs from time column: ', num2str(fs)]);

rx = data(:,2);
tx = data(:,3);

valid_idx = ~isnan(tx) & ~isnan(rx);
tx = tx(valid_idx);
rx = rx(valid_idx);

tx = tx(2:end);
rx = rx(2:end);

%% ===============================
% 2. PREPROCESSING
%% ===============================

tx = tx - mean(tx);
rx = rx - mean(rx);

tx = tx / max(abs(tx));
rx = rx / max(abs(rx));

%% ===============================
% 3. DELAY ALIGNMENT
%% ===============================

[c,lags] = xcorr(rx, tx);
[~,I] = max(abs(c));
delay = lags(I);

disp(['Estimated delay (samples): ', num2str(delay)]);

if delay > 0
    rxc = [rx(delay+1:end); zeros(delay,1)];
elseif delay < 0
    d = abs(delay);
    rxc = [zeros(d,1); rx(1:end-d)];
else
    rxc = rx;
end

disp(['Correlation after alignment: ', num2str(corr(tx, rxc))]);

%% ===============================
% 4. DIFFERENCE SIGNAL
%% ===============================

x = rxc - tx;
x = x - mean(x);

figure;
subplot(3,1,1); plot(t, tx); title('TX');
subplot(3,1,2); plot(t, rxc); title('Aligned RX');
subplot(3,1,3); plot(t, x); title('Difference Signal');

%% ===============================
% 5. VMD (Stage 1 of JASD)
%% ===============================

numIMF = 5;

imf = vmd(x, ...
    'NumIMF', numIMF);

% IMPORTANT: DO NOT TRANSPOSE
IMFs = imf;

%% ===============================
% 6. CORRELATION SELECTION
%% ===============================

selected_IMFs = [];

for i = 1:numIMF
    Ri = corr(x, IMFs(:,i));
    fprintf('IMF %d correlation = %.4f\n', i, Ri);
    
    if Ri > 0.25
        selected_IMFs = [selected_IMFs IMFs(:,i)];
    end
end

x_rec = sum(selected_IMFs,2);

figure;
plot(t, x_rec);
title('Reconstructed Signal After VMD');

%% ===============================
% 7. ACMD (Stage 2 of JASD)
%% ===============================

signal = x_rec;
residual = signal;

numModes_ACMD = 3;
ACMD_modes = zeros(length(signal), numModes_ACMD);

beta = 1e-4;
gamma = 1e-5;
maxIter = 40;

for m = 1:numModes_ACMD
    
    analytic_sig = hilbert(residual);
    inst_phase = unwrap(angle(analytic_sig));
    inst_freq = [0; diff(inst_phase)] * fs/(2*pi);
    f_est = medfilt1(inst_freq, 51);
    
    for iter = 1:maxIter
        
        phi = 2*pi*cumsum(f_est)/fs;
        C = cos(phi);
        S = sin(phi);
        
        G = [C S];
        v = (G'*G + beta*eye(2)) \ (G'*residual);
        
        p = v(1)*C;
        q = v(2)*S;
        mode = p + q;
        
        analytic_mode = hilbert(mode);
        new_phase = unwrap(angle(analytic_mode));
        new_freq = [0; diff(new_phase)] * fs/(2*pi);
        
        f_est = (1-gamma)*f_est + gamma*new_freq;
    end
    
    ACMD_modes(:,m) = mode;
    residual = residual - mode;
end

figure;
for i = 1:numModes_ACMD
    subplot(numModes_ACMD,1,i)
    plot(ACMD_modes(:,i))
    title(['ACMD Mode ', num2str(i)])
end

%% ===============================
% 8. FINAL ENVELOPE SPECTRUM (FULL JASD)
%% ===============================

target_mode = ACMD_modes(:,end);

env = abs(hilbert(target_mode));
env = env - mean(env);      % remove DC

f = (0:N-1)*(fs/N);
env_fft = abs(fft(env));

figure;
plot(f, env_fft);
xlim([0 fs/4]);
title('Envelope Spectrum After Full JASD');
xlabel('Frequency (Hz)');
ylabel('Amplitude');

disp('FULL JASD processing completed.');

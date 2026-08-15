%data
rounds = 5:5:50;
acc_025 = [0.141, 0.267, 0.345, 0.403, 0.434, 0.453, 0.470, 0.486, 0.495, 0.504];
acc_050 = [0.112, 0.271, 0.359, 0.408, 0.436, 0.458, 0.471, 0.484, 0.494, 0.501];
acc_100 = [0.1418, 0.2784, 0.3536, 0.4029, 0.4366, 0.4581, 0.4738, 0.4876, 0.4978, 0.5046];

%plotting
figure('Position', [100, 100, 600, 400]);
plot(rounds, acc_025, '-o', 'LineWidth', 1.5, 'MarkerSize', 6); hold on;
plot(rounds, acc_050, '-s', 'LineWidth', 1.5, 'MarkerSize', 6);
plot(rounds, acc_100, '-^', 'LineWidth', 1.5, 'MarkerSize', 6);

%Formatting
xlabel('Communication Rounds', 'FontName', 'Times New Roman', 'FontSize', 12);
ylabel('Test Accuracy', 'FontName', 'Times New Roman', 'FontSize', 12);
title('Convergence across Activation Rates', 'FontName', 'Times New Roman', 'FontSize', 14);
legend('25% Activation', '50% Activation', '100% Activation (Baseline)', ...
       'Location', 'southeast', 'FontName', 'Times New Roman');
grid on;
set(gca, 'FontName', 'Times New Roman', 'FontSize', 11);
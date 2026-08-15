%--verify_gradients ===
activation_rates = categorical({'100%', '50%', '25%'});
activation_rates = reordercats(activation_rates, {'100%', '50%', '25%'});

%t_ps and t_adj in sec
time_ps = [2.547, 1.441, 0.681];   
time_adjoint = [0.232, 0.202, 0.195];
%Speedup
speedup = time_ps ./ time_adjoint; 

%y axis
figure('Position', [400, 400, 750, 450]);
%Bar chart
yyaxis left
b = bar(activation_rates, [time_ps; time_adjoint]', 'grouped');
b(1).FaceColor = [0.15, 0.35, 0.60]; %Parameter-Shift
b(2).FaceColor = [0.45, 0.65, 0.85]; %Adjoint
ylabel('Execution Time per Step (seconds)', 'FontName', 'Times New Roman', 'FontSize', 12);
ylim([0, max(time_ps) * 1.2]);

%Speedup Factor
yyaxis right
p = plot(activation_rates, speedup, '-s', 'Color', [0.85, 0.40, 0.15], 'LineWidth', 2, 'MarkerSize', 8, 'MarkerFaceColor', [0.85, 0.40, 0.15]);
ylabel('Speedup Factor (Adjoint vs PS)', 'FontName', 'Times New Roman', 'FontSize', 12);
ylim([0, max(speedup) * 1.5]);

%formatting & labeling
xlabel('Activation Rate', 'FontName', 'Times New Roman', 'FontSize', 12);
title('Gradient Equivalence: Adjoint vs Parameter-Shift', 'FontName', 'Times New Roman', 'FontSize', 14);

%legend
legend([b(1), b(2), p], {'Parameter-Shift Time', 'Adjoint Time', 'Speedup Multiplier'}, ...
    'Location', 'northwest', 'FontName', 'Times New Roman', 'FontSize', 11);

annotation_str = '$\max | \nabla_{ps} - \nabla_{adj} | \approx 3.55 \times 10^{-15}$';
dim = [0.45 0.75 0.4 0.1];
annotation('textbox', dim, 'String', annotation_str, 'FitBoxToText', 'on', ...
    'BackgroundColor', [0.95 0.95 0.95], 'EdgeColor', 'k', ...
    'Interpreter', 'latex', 'FontSize', 13, 'HorizontalAlignment', 'center');

grid on;
set(gca, 'FontName', 'Times New Roman', 'FontSize', 11);
// SPDX-FileCopyrightText: 2026 birdman311
// SPDX-License-Identifier: MIT

#pragma once

#include <QDialog>

#include "yuzu/construct_looks.h"

class QCheckBox;
class QComboBox;
class QFontComboBox;
class QFormLayout;
class QLabel;
class QLineEdit;
class QPlainTextEdit;
class QPushButton;
class QSlider;
class QSpinBox;

// Editor for a Construct look, in tabs: colours, glyph ribbons (per bar, own messages, secrets),
// game list background (picture or animated GIF, own text, logo), font and corners, and extra style
// rules. "Preview" applies it to the whole app until the editor closes; "Save" writes the look file
// into the looks folder.
class ConfigureLookDialog : public QDialog {
public:
    ConfigureLookDialog(const ConstructLooks::Look& start, const QString& restore_theme,
                        QWidget* parent = nullptr);
    ~ConfigureLookDialog() override;

    // The saved look (valid after the dialog was accepted).
    const ConstructLooks::Look& SavedLook() const {
        return look;
    }

private:
    ConstructLooks::Look Current() const;
    void LoadInto(const ConstructLooks::Look& l);
    void Preview();
    void RestoreTheme();
    bool SaveAndAccept();
    QPushButton* AddColorButton(const QString& label, QColor* color, QFormLayout* form);
    void UpdateSwatch(QPushButton* button, const QColor& color);
    bool PickImage(QByteArray* target, const QString& title);
    void UpdateImageLabels();

    ConstructLooks::Look look;
    QString restore_theme;
    bool previewed = false;

    // look
    QLineEdit* name_edit;
    QLineEdit* author_edit;
    QComboBox* base_combo;
    // colours
    QColor background, panel, text, accent, glow, ribbon_color;
    QPushButton* background_button;
    QPushButton* panel_button;
    QPushButton* text_button;
    QPushButton* accent_button;
    QPushButton* glow_button;
    // glyphs
    QCheckBox* ribbons_check;
    QCheckBox* top_check;
    QCheckBox* bottom_check;
    QCheckBox* secrets_check;
    QSlider* speed_slider;
    QPushButton* ribbon_color_button;
    QPlainTextEdit* top_messages_edit;
    QPlainTextEdit* bottom_messages_edit;
    // background
    QByteArray bg_image;
    QList<ConstructLooks::LookItem> items;
    QLabel* bg_image_label;
    QLabel* items_label;
    QComboBox* fit_combo;
    QSlider* opacity_slider;
    // font
    QCheckBox* custom_font_check;
    QFontComboBox* font_combo;
    QSpinBox* font_size_spin;
    QSpinBox* corner_spin;
    // advanced
    QPlainTextEdit* extra_edit;
};

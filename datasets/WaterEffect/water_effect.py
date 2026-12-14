import numpy as np
import json

class WaterEffectGenerator:
    def __init__(self):
        self.red_wavelength_range = range(630,745,10)
        self.green_wavelength_range = range(500,575,10)
        self.blue_wavelength_range = range(460,495,10)
        self.water_types = [
            "Jerlov IB", "Jerlov II", "Jerlov III",
            "Jerlov 1C", "Jerlov 3C", "Jerlov 5C"
        ]
        self.jerlov_coefficients = None
        with open("./datasets/WaterEffect/jerlov_coefficients.json", 'r') as f:
            self.jerlov_coefficients = json.load(f)

        self.backscatter_colors = []
        with open("./datasets/WaterEffect/backscatter_color.txt", 'r') as f:
            for line in f:
                line = line.strip()
                if line and ':' in line and line.endswith(']'):
                    _, color_str = line.split(":", 1)
                    color_str = color_str.strip()[1:-1]
                    color_values = [float(x.strip()) for x in color_str.split(',')]
                    self.backscatter_colors.append(color_values)

    def generate_water_params(self, rng):
        red_wave = str(rng.choice(self.red_wavelength_range))
        green_wave = str(rng.choice(self.green_wavelength_range))
        blue_wave = str(rng.choice(self.blue_wavelength_range))
        water_type = rng.choice(self.water_types)


        att_red = self.jerlov_coefficients[red_wave][water_type]['a']
        bsc_red = self.jerlov_coefficients[red_wave][water_type]['b']
        att_green = self.jerlov_coefficients[green_wave][water_type]['a']
        bsc_green = self.jerlov_coefficients[green_wave][water_type]['b']
        att_blue = self.jerlov_coefficients[blue_wave][water_type]['a']
        bsc_blue = self.jerlov_coefficients[blue_wave][water_type]['b']
        attenuation = [att_red, att_green, att_blue]
        backscatter = [bsc_red, bsc_green, bsc_blue]
        backscatter_color = rng.choice(self.backscatter_colors)

        params = {
            "attenuation": attenuation,
            "backscatter": backscatter,
            "backscatter_color": backscatter_color,
        }
        return params

    def add_water_effect(self, image, depth, water_params):
        """
        Apply underwater effect to the RGB image using atmospheric scattering model
        Formula: I = J * e^(-β1*d) + A * (1 - e^(-β2*d))
        Where:
        - I: observed underwater image range:[0,1]
        - J: original clear image (input)
        - β1: attenuation coefficient per channel
        - β2: backscatter coefficient per channel
        - d: depth (distance from camera)
        - A: atmospheric light (backscatter color per channel)
        """
        image = image.astype(np.float32) / 255.0

        atten_beta = np.array(water_params["attenuation"])
        backscatter_beta = np.array(water_params["backscatter"])
        backscatter_color = np.array(water_params["backscatter_color"])

        if len(depth.shape) == 2:
            depth_expanded = depth[:, :, np.newaxis]
        else:
            depth_expanded = depth

        atten_transmission = np.exp(-atten_beta * depth_expanded)
        backscatter_transmission = np.exp(-backscatter_beta * depth_expanded)


        uw_image = (image * atten_transmission +
                    backscatter_color * (1 - backscatter_transmission))

        uw_image = np.clip(uw_image, 0, 1)
        uw_image_uint8 = (uw_image * 255).astype(np.uint8)

        return uw_image_uint8

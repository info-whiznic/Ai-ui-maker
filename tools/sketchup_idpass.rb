# AI Facade Render Maker - SketchUp "ID pass" export
# Run:  Extensions > AI Facade ID Pass   (load it the same way as facade_ai_export.rb)
#
# Saves two files for the SAME camera/size:
#   <model>_idpass.png     every material painted in its own flat, saturated colour
#   <model>_idlegend.json  colour -> material name
# In the app (Objects/Regions editor) choose the ID pass file (and legend), press Select surface and click:
# the whole material is selected exactly, no guessing from colours. Your model is left untouched.
# Export your normal image from the SAME view first (facade_ai_export.rb) so the two line up.

require 'sketchup.rb'
require 'json'

module FacadeAIIdPass
  def self.hsv_hex(h, s, v)
    c = v * s; x = c * (1 - ((h / 60.0) % 2 - 1).abs); m = v - c
    r, g, b = case (h / 60).floor % 6
              when 0 then [c, x, 0] when 1 then [x, c, 0] when 2 then [0, c, x]
              when 3 then [0, x, c] when 4 then [x, 0, c] else [c, 0, x] end
    format('#%02x%02x%02x', ((r + m) * 255).round, ((g + m) * 255).round, ((b + m) * 255).round)
  end

  def self.each_face(entities, &blk)
    entities.each do |e|
      case e
      when Sketchup::Face then blk.call(e)
      when Sketchup::Group then each_face(e.entities, &blk)
      when Sketchup::ComponentInstance then each_face(e.definition.entities, &blk)
      end
    end
  end

  def self.run
    model = Sketchup.active_model
    view = model.active_view
    input = UI.inputbox(['Image width (px)', 'Folder'], ['2560', (model.path.empty? ? Dir.home : File.dirname(model.path))], 'AI Facade ID Pass')
    return unless input
    width = [[input[0].to_i, 640].max, 8000].min
    folder = input[1].to_s
    return UI.messagebox("Folder not found:\n#{folder}") unless File.directory?(folder)

    names = []
    each_face(model.entities) { |f| names << (f.material ? f.material.display_name : '(no material)') ; names << (f.back_material ? f.back_material.display_name : '(no material)') }
    names.uniq!
    n = [names.length, 1].max
    colors = {}
    names.each_with_index { |nm, i| colors[nm] = hsv_hex((i * 360.0 / n) % 360, 1.0, 1.0) }

    ro = model.rendering_options; si = model.shadow_info
    saved = { shadows: si['DisplayShadows'], edges: ro['EdgeDisplayMode'], sil: ro['DrawSilhouettes'], bg: ro['BackgroundColor'],
              ground: ro['DrawGround'], horizon: ro['DrawHorizon'] }
    base = File.basename(model.path, '.skp'); base = 'model' if base.empty?
    begin
      model.start_operation('AI ID pass', true)
      mats = {}
      colors.each { |nm, hex| m = model.materials.add("AIID_#{nm}"); m.color = Sketchup::Color.new(hex); m.alpha = 1.0; mats[nm] = m }
      each_face(model.entities) do |f|
        f.material = mats[f.material ? f.material.display_name : '(no material)'] rescue nil
        f.back_material = mats[f.back_material ? f.back_material.display_name : '(no material)'] rescue nil
      end
      si['DisplayShadows'] = false
      ro['EdgeDisplayMode'] = false; ro['DrawSilhouettes'] = false
      ro['BackgroundColor'] = Sketchup::Color.new(0, 0, 0)
      ro['DrawGround'] = false; ro['DrawHorizon'] = false rescue nil
      view.refresh
      ratio = view.vpheight.to_f / [view.vpwidth, 1].max
      png = File.join(folder, "#{base}_idpass.png")
      view.write_image(filename: png, width: width, height: (width * ratio).round, antialias: false, transparent: false)
      File.write(File.join(folder, "#{base}_idlegend.json"), JSON.pretty_generate(colors.invert))
    ensure
      model.abort_operation      # removes the temporary colours: your model is unchanged
      si['DisplayShadows'] = saved[:shadows]
      ro['EdgeDisplayMode'] = saved[:edges]; ro['DrawSilhouettes'] = saved[:sil]; ro['BackgroundColor'] = saved[:bg]
      ro['DrawGround'] = saved[:ground]
    end
    UI.messagebox("Saved #{base}_idpass.png and #{base}_idlegend.json in\n#{folder}\n\nAnti-aliasing is off so colours stay exact.")
  end

  unless file_loaded?(__FILE__)
    UI.menu('Extensions').add_item('AI Facade ID Pass') { FacadeAIIdPass.run }
    file_loaded(__FILE__)
  end
end
